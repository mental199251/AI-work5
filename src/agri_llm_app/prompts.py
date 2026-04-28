"""Prompt templates for agricultural pest and disease instruction tuning."""

SYSTEM_PROMPT = (
    "你是一名农业病虫害诊断助手。请根据用户描述的作物症状，"
    "判断最可能的病虫害名称，并给出简明、可执行的防治建议。"
)


def build_instruction(symptom: str, crop: str | None = None) -> str:
    crop_hint = f"作物：{crop}\n" if crop else ""
    return (
        f"{crop_hint}"
        f"症状描述：{symptom}\n"
        "请识别最可能的病虫害名称，并给出防治方案。"
    )


def build_answer(name: str, control: str, category: str | None = None) -> str:
    label = "病虫害名称"
    if category == "病害":
        label = "病害名称"
    elif category == "虫害":
        label = "虫害名称"
    return f"{label}：{name}\n防治建议：{control}"


def to_alpaca_record(record: dict) -> dict:
    return {
        "instruction": build_instruction(record["symptom"], record.get("crop")),
        "input": "",
        "output": build_answer(record["name"], record["control"], record.get("category")),
        "system": SYSTEM_PROMPT,
    }


def to_chatml_record(record: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_instruction(record["symptom"], record.get("crop"))},
            {"role": "assistant", "content": build_answer(record["name"], record["control"], record.get("category"))},
        ]
    }
