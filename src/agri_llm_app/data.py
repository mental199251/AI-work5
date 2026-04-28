"""Dataset loading and cleaning for agricultural pest and disease spreadsheets."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

NAME_COL = "中文名称"
SYMPTOM_COL = "危害症状"
CONTROL_COL = "防治方法"


@dataclass
class LoadResult:
    records: list[dict]
    skipped_files: list[dict]


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value)
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def stable_id(*parts: str) -> str:
    raw = "||".join(parts).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def infer_category(path: Path) -> str:
    parts = set(path.parts)
    if "病害" in parts:
        return "病害"
    if "虫害" in parts:
        return "虫害"
    return "未知"


def infer_crop(path: Path) -> str:
    if len(path.parts) >= 2:
        return path.parent.name
    return ""


def iter_spreadsheets(raw_dir: Path) -> Iterable[Path]:
    yield from sorted(raw_dir.rglob("*.xlsx"))
    yield from sorted(raw_dir.rglob("*.xls"))


def read_spreadsheet(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return pd.read_excel(path, sheet_name=0, engine="openpyxl")
    if suffix == ".xls":
        return pd.read_excel(path, sheet_name=0, engine="xlrd")
    raise ValueError(f"Unsupported file type: {path}")


def load_dataset(raw_dir: Path) -> LoadResult:
    records: list[dict] = []
    skipped: list[dict] = []

    for file_path in iter_spreadsheets(raw_dir):
        try:
            df = read_spreadsheet(file_path)
        except Exception as exc:
            skipped.append({"file": str(file_path), "reason": f"read_error: {exc}"})
            continue

        missing = [col for col in [NAME_COL, SYMPTOM_COL, CONTROL_COL] if col not in df.columns]
        if missing:
            skipped.append({"file": str(file_path), "reason": f"missing_columns: {missing}"})
            continue

        category = infer_category(file_path)
        crop = infer_crop(file_path)
        for row_idx, row in df.iterrows():
            name = normalize_text(row.get(NAME_COL))
            symptom = normalize_text(row.get(SYMPTOM_COL))
            control = normalize_text(row.get(CONTROL_COL))
            if not name or not symptom or not control:
                continue

            record = {
                "id": stable_id(str(file_path), str(row_idx), name, symptom),
                "name": name,
                "symptom": symptom,
                "control": control,
                "crop": crop,
                "category": category,
                "source_file": str(file_path),
                "row_index": int(row_idx),
            }
            records.append(record)

    return LoadResult(records=deduplicate(records), skipped_files=skipped)


def deduplicate(records: list[dict]) -> list[dict]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[dict] = []
    for record in records:
        key = (record["name"], record["symptom"], record["control"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return unique


def split_records(records: list[dict], test_ratio: float = 0.2, seed: int = 42) -> tuple[list[dict], list[dict]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    test_size = max(1, int(round(len(shuffled) * test_ratio))) if shuffled else 0
    test = shuffled[:test_size]
    train = shuffled[test_size:]
    return train, test


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
