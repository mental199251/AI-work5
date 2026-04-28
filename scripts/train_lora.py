#!/usr/bin/env python3
"""LoRA instruction tuning with Transformers and PEFT.

This script is intended for a GPU environment with torch, transformers,
datasets, peft, and accelerate installed.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--train_file", type=Path, default=ROOT / "data" / "processed" / "instruction_train.jsonl")
    parser.add_argument("--eval_file", type=Path, default=ROOT / "data" / "processed" / "instruction_test.jsonl")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "agri-lora")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target modules. The default fits LLaMA/Qwen-style models.",
    )
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    return parser.parse_args()


def require_training_deps():
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependency. Install with: "
            "python3 -m pip install torch transformers datasets peft accelerate\n"
            f"Original error: {exc}"
        ) from exc
    return {
        "torch": torch,
        "load_dataset": load_dataset,
        "LoraConfig": LoraConfig,
        "TaskType": TaskType,
        "get_peft_model": get_peft_model,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "DataCollatorForLanguageModeling": DataCollatorForLanguageModeling,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
    }


def main() -> None:
    args = parse_args()
    deps = require_training_deps()
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = world_size > 1

    tokenizer = deps["AutoTokenizer"].from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": deps["torch"].float16 if deps["torch"].cuda.is_available() else deps["torch"].float32,
    }
    if deps["torch"].cuda.is_available():
        model_kwargs["device_map"] = {"": local_rank} if is_distributed else "auto"

    model = deps["AutoModelForCausalLM"].from_pretrained(args.model_name_or_path, **model_kwargs)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    lora_config = deps["LoraConfig"](
        task_type=deps["TaskType"].CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[item.strip() for item in args.lora_target_modules.split(",") if item.strip()],
    )
    model = deps["get_peft_model"](model, lora_config)
    model.print_trainable_parameters()

    dataset = deps["load_dataset"](
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.eval_file)},
    )

    def format_example(example: dict) -> str:
        system = example.get("system") or ""
        instruction = example.get("instruction") or ""
        user_input = example.get("input") or ""
        output = example.get("output") or ""
        prompt = f"<|system|>\n{system}\n<|user|>\n{instruction}\n{user_input}\n<|assistant|>\n{output}"
        return prompt + tokenizer.eos_token

    def tokenize_batch(batch: dict) -> dict:
        size = len(batch["instruction"])
        texts = [format_example({key: batch[key][idx] for key in batch}) for idx in range(size)]
        tokenized = tokenizer(texts, max_length=args.max_length, truncation=True)
        tokenized["labels"] = [ids.copy() for ids in tokenized["input_ids"]]
        return tokenized

    tokenized = dataset.map(tokenize_batch, batched=True, remove_columns=dataset["train"].column_names)

    training_args = deps["TrainingArguments"](
        output_dir=str(args.output_dir),
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        evaluation_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        fp16=deps["torch"].cuda.is_available(),
        warmup_ratio=args.warmup_ratio,
        optim="adamw_torch",
        ddp_find_unused_parameters=False if is_distributed else None,
    )

    trainer = deps["Trainer"](
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=deps["DataCollatorForLanguageModeling"](tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))


if __name__ == "__main__":
    main()
