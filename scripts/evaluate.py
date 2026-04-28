#!/usr/bin/env python3
"""Evaluate diagnosis accuracy and response latency on the test set."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agri_llm_app.data import read_jsonl
from agri_llm_app.retriever import SymptomRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", type=Path, default=ROOT / "data" / "processed" / "triples.jsonl")
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "processed" / "test.jsonl")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "evaluation_report.md")
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    kb_records = read_jsonl(args.kb)
    test_records = read_jsonl(args.test)
    retriever = SymptomRetriever(kb_records)

    correct = 0
    topk_correct = 0
    latencies: list[float] = []
    mistakes: list[dict] = []
    examples: list[dict] = []

    for record in test_records:
        results = retriever.search(record["symptom"], top_k=args.top_k)
        predicted = results[0]
        latencies.append(predicted.response_time_ms)
        names = [item.name for item in results]
        is_correct = predicted.name == record["name"]
        if is_correct:
            correct += 1
        if record["name"] in names:
            topk_correct += 1
        else:
            mistakes.append(
                {
                    "expected": record["name"],
                    "predicted": predicted.name,
                    "crop": record.get("crop", ""),
                    "category": record.get("category", ""),
                    "score": predicted.score,
                    "symptom": record["symptom"][:180],
                }
            )
        if len(examples) < 3:
            examples.append(
                {
                    "query": record["symptom"],
                    "expected": record["name"],
                    "predicted": predicted.name,
                    "control": predicted.control,
                    "latency_ms": predicted.response_time_ms,
                }
            )

    total = len(test_records)
    accuracy = correct / total if total else 0.0
    topk_accuracy = topk_correct / total if total else 0.0
    avg_latency = statistics.mean(latencies) if latencies else 0.0

    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(total, accuracy, topk_accuracy, avg_latency, mistakes, examples, args.top_k)
    args.report.write_text(report, encoding="utf-8")

    metrics_path = args.report.with_suffix(".json")
    metrics_path.write_text(
        json.dumps(
            {
                "total": total,
                "accuracy": accuracy,
                "topk_accuracy": topk_accuracy,
                "avg_latency_ms": avg_latency,
                "mistake_count": len(mistakes),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Test records: {total}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Top-{args.top_k} accuracy: {topk_accuracy:.2%}")
    print(f"Average latency: {avg_latency:.2f} ms")
    print(f"Report: {args.report}")


def build_report(
    total: int,
    accuracy: float,
    topk_accuracy: float,
    avg_latency: float,
    mistakes: list[dict],
    examples: list[dict],
    top_k: int,
) -> str:
    lines = [
        "# 农业病虫害识别实验报告草稿",
        "",
        "## 数据与评估设置",
        "",
        f"- 测试样本数：{total}",
        "- 评估输入：测试集中的症状描述",
        "- 评估输出：病虫害名称与防治建议",
        "- 演示原型：基于清洗后的三联知识库进行症状相似度检索",
        "",
        "## 性能结果",
        "",
        f"- Top-1 识别准确率：{accuracy:.2%}",
        f"- Top-{top_k} 命中率：{topk_accuracy:.2%}",
        f"- 平均响应时间：{avg_latency:.2f} ms",
        "",
        "## 典型测试案例",
        "",
    ]
    for idx, item in enumerate(examples, start=1):
        lines.extend(
            [
                f"### 案例 {idx}",
                "",
                f"- 输入症状：{item['query']}",
                f"- 期望名称：{item['expected']}",
                f"- 输出名称：{item['predicted']}",
                f"- 响应时间：{item['latency_ms']:.2f} ms",
                f"- 防治建议：{item['control']}",
                "",
            ]
        )

    lines.extend(["## 错误案例分析", ""])
    if not mistakes:
        lines.append("本轮测试未发现 Top-1 识别错误。")
    else:
        lines.append("以下为部分未命中的案例，主要原因通常是症状描述过短、不同病虫害共用高频症状词，或作物线索不足。")
        lines.append("")
        for item in mistakes[:10]:
            lines.extend(
                [
                    f"- 作物/类别：{item['crop']} / {item['category']}",
                    f"  期望：{item['expected']}；预测：{item['predicted']}；score={item['score']:.4f}",
                    f"  症状摘要：{item['symptom']}",
                    "",
                ]
            )

    lines.extend(
        [
            "## 优化建议",
            "",
            "- 对错误样本补充 2-3 条更明确的症状描述，尤其补充作物、发病部位、病斑颜色、形态和发生条件。",
            "- 微调训练时使用清洗后的 `instruction_train.jsonl`，并将错误案例加入下一轮训练集。",
            "- 若使用真实大模型推理，可把检索到的候选三联作为上下文，让模型生成更自然的防治建议。",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
