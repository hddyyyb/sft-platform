import json
import os
from typing import Any, Dict

import pandas as pd


def write_dataset_report(
    report_path: str,
    train_path: str,
    eval_path: str,
    dropped: int,
    dedup_before: int,
    dedup_after: int,
    cfg: Dict[str, Any],
) -> None:
    train_df = pd.read_parquet(train_path)
    eval_df = pd.read_parquet(eval_path)

    def summarize(df: pd.DataFrame) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        out["rows"] = int(len(df))
        out["tasks"] = df["task"].value_counts().to_dict() if "task" in df.columns else {}
        char_lens = []
        for msgs in df["messages"].tolist():
            s = ""
            for m in msgs:
                s += str(m.get("content", ""))
            char_lens.append(len(s))
        out["avg_chars"] = float(sum(char_lens) / max(1, len(char_lens)))
        out["p95_chars"] = float(pd.Series(char_lens).quantile(0.95)) if char_lens else 0.0
        return out

    report = {
        "train": summarize(train_df),
        "eval": summarize(eval_df),
        "dropped": dropped,
        "dedup_before": dedup_before,
        "dedup_after": dedup_after,
        "train_path": train_path,
        "eval_path": eval_path,
    }

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("#DatasetReport\n\n")
        f.write(json.dumps(report, ensure_ascii=False, indent=2))

    with open(os.path.splitext(report_path)[0] + ".json", "w", encoding="utf-8") as jf:
        json.dump(report, jf, ensure_ascii=False, indent=2)
