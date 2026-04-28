#!/usr/bin/env python3
"""Command-line demo for agricultural pest and disease diagnosis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agri_llm_app.data import read_jsonl
from agri_llm_app.retriever import SymptomRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "triples.jsonl")
    parser.add_argument("--query", type=str, default="")
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def print_results(query: str, retriever: SymptomRetriever, top_k: int) -> None:
    results = retriever.search(query, top_k=top_k)
    best = results[0]
    print("\n输入症状：")
    print(query)
    print("\n诊断结果：")
    print(f"作物：{best.crop}")
    print(f"类别：{best.category}")
    print(f"病虫害名称：{best.name}")
    print(f"匹配分数：{best.score:.4f}")
    print(f"响应时间：{best.response_time_ms:.2f} ms")
    print("\n防治建议：")
    print(best.control)
    if len(results) > 1:
        print("\n候选结果：")
        for item in results[1:]:
            print(f"- {item.crop} {item.category} {item.name}，score={item.score:.4f}")


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.data)
    retriever = SymptomRetriever(records)

    if args.query:
        print_results(args.query, retriever, args.top_k)
        return

    print("农业病虫害诊断演示。输入症状描述，按 Ctrl-D 退出。")
    while True:
        try:
            query = input("\n症状描述> ").strip()
        except EOFError:
            print()
            break
        if not query:
            continue
        print_results(query, retriever, args.top_k)


if __name__ == "__main__":
    main()
