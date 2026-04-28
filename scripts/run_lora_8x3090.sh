#!/usr/bin/env bash
set -euo pipefail

if [ -z "${MODEL_PATH:-}" ]; then
  echo "Please set MODEL_PATH to a local base model path, for example:"
  echo "MODEL_PATH=/data/models/Qwen2.5-7B-Instruct bash scripts/run_lora_8x3090.sh"
  exit 1
fi

source .venv/bin/activate

python scripts/prepare_dataset.py --raw-dir 农业病虫害 --out-dir data/processed

accelerate launch \
  --num_processes 8 \
  --mixed_precision fp16 \
  scripts/train_lora.py \
  --model_name_or_path "$MODEL_PATH" \
  --train_file data/processed/instruction_train.jsonl \
  --eval_file data/processed/instruction_test.jsonl \
  --output_dir outputs/agri-lora \
  --max_length 1024 \
  --num_train_epochs 3 \
  --learning_rate 2e-4 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --gradient_checkpointing \
  --logging_steps 5 \
  --eval_steps 50 \
  --save_steps 50

python scripts/evaluate.py \
  --kb data/processed/triples.jsonl \
  --test data/processed/test.jsonl \
  --report reports/evaluation_report.md
