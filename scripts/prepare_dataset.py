#!/usr/bin/env python3
"""Prepare agricultural pest and disease triples and instruction data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agri_llm_app.data import load_dataset, split_records, write_jsonl
from agri_llm_app.prompts import to_alpaca_record, to_chatml_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "农业病虫害")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--format", choices=["alpaca", "chatml"], default="alpaca")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = load_dataset(args.raw_dir)
    train, test = split_records(result.records, test_ratio=args.test_ratio, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "triples.jsonl", result.records)
    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "test.jsonl", test)

    converter = to_alpaca_record if args.format == "alpaca" else to_chatml_record
    write_jsonl(args.out_dir / "instruction_train.jsonl", (converter(record) for record in train))
    write_jsonl(args.out_dir / "instruction_test.jsonl", (converter(record) for record in test))

    dataset_info = {
        "raw_dir": str(args.raw_dir),
        "total_records": len(result.records),
        "train_records": len(train),
        "test_records": len(test),
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "instruction_format": args.format,
        "fields": {
            "name": "病虫害名称",
            "symptom": "症状描述",
            "control": "防治方案",
            "crop": "作物",
            "category": "病害/虫害",
        },
        "skipped_files": result.skipped_files,
    }
    (args.out_dir / "dataset_info.json").write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8")

    llamafactory_info = {
        "agri_pest_disease": {
            "file_name": str((args.out_dir / "instruction_train.jsonl").resolve()),
            "formatting": "alpaca",
            "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"},
        }
    }
    (args.out_dir / "llamafactory_dataset_info.json").write_text(
        json.dumps(llamafactory_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Loaded records: {len(result.records)}")
    print(f"Train records: {len(train)}")
    print(f"Test records: {len(test)}")
    print(f"Skipped files: {len(result.skipped_files)}")
    if result.skipped_files:
        print("Skipped file details are written to dataset_info.json")


if __name__ == "__main__":
    main()
