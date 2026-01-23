import re
from typing import Any, Dict, Optional


def _chinese_ratio(s: str) -> float:
    if not s:
        return 0.0
    chinese = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return chinese / max(1, len(s))


def clean_record(record: Dict[str, Any], cleaning_cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not cleaning_cfg or not bool(cleaning_cfg.get("enable", True)):
        return record

    min_zh = float(cleaning_cfg.get("min_chinese_ratio", 0.0))
    drop_if_contains = cleaning_cfg.get("drop_if_contains", []) or []

    # 拼一个文本用于规则检查
    text_parts = []
    msgs = record.get("messages") or []
    for m in msgs:
        text_parts.append(str(m.get("content", "")))
    text = "\n".join(text_parts)

    for bad in drop_if_contains:
        if bad and bad in text:
            return None

    if min_zh > 0 and _chinese_ratio(text) < min_zh:
        return None

    # 可选：空白归一
    if bool(cleaning_cfg.get("normalize_whitespace", True)):
        for m in msgs:
            c = str(m.get("content", ""))
            c = re.sub(r"[ \t]+", " ", c)
            c = re.sub(r"\n{3,}", "\n\n", c).strip()
            m["content"] = c
        record["messages"] = msgs

    return record
