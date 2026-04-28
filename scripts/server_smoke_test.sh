#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate

python scripts/prepare_dataset.py --raw-dir 农业病虫害 --out-dir data/processed
python scripts/evaluate.py \
  --kb data/processed/triples.jsonl \
  --test data/processed/test.jsonl \
  --report reports/evaluation_report.md

python scripts/demo.py \
  --data data/processed/triples.jsonl \
  --query "水稻叶片出现暗绿色水渍状病斑，逐渐扩大呈纺锤形"
