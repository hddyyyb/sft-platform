import argparse
import os
import random
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml
from tqdm import tqdm

from .cleaners import clean_record
from .dedup import SimhashDeduper
from .stats import write_dataset_report


def _read_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _add_system(messages: List[Dict[str, str]], system_prompt: str) -> List[Dict[str, str]]:
    if not system_prompt:
        return messages
    if messages and messages[0].get("role") == "system":
        return messages
    return [{"role": "system", "content": system_prompt}] + messages


def _take(ds, n: Optional[int]):
    if n is None:
        return ds
    try:
        return ds.select(range(min(n, len(ds))))
    except Exception:
        return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = _read_yaml(args.config)
    seed = int(cfg.get("project", {}).get("seed", 42))
    random.seed(seed)

    paths = cfg.get("paths", {})
    output_dir = paths.get("output_dir", "outputs/datasets")
    report_path = cfg.get("stats", {}).get("report_path", "outputs/reports/dataset_report.md")

    dataset_cfg = cfg.get("dataset", {})
    schema = dataset_cfg.get("schema", "messages")
    if schema != "messages":
        raise ValueError("当前实现只支持schema=messages")

    output_name = dataset_cfg.get("output_name", "ultrachat_200k_sft")
    out_ds_dir = os.path.join(output_dir, output_name)
    _ensure_dir(out_ds_dir)
    _ensure_dir(os.path.dirname(report_path))

    cleaning_cfg = cfg.get("cleaning", {})
    dedup_cfg = cfg.get("dedup", {})
    format_cfg = cfg.get("format", {})

    add_system_prompt = bool(format_cfg.get("add_system_prompt", True))
    system_prompt = str(format_cfg.get("system_prompt", "")).strip()

    source = str(dataset_cfg.get("source", "files")).lower()

    items: List[Dict[str, Any]] = []
    dropped = 0

    if source == "hf":
        from datasets import load_dataset

        hf_name = dataset_cfg["hf_name"]
        train_split = dataset_cfg.get("hf_train_split", "train_sft")
        eval_split = dataset_cfg.get("hf_eval_split", "test_sft")
        train_take = dataset_cfg.get("hf_train_take")
        eval_take = dataset_cfg.get("hf_eval_take")

        train_ds = load_dataset(hf_name, split=train_split)
        eval_ds = load_dataset(hf_name, split=eval_split)

        train_ds = _take(train_ds, train_take)
        eval_ds = _take(eval_ds, eval_take)

        def convert(split_ds, task_name: str):
            nonlocal dropped, items
            for r in tqdm(split_ds, desc=f"hf:{hf_name}:{task_name}"):
                # UltraChat200k的SFT split里一般就有messages字段
                msgs = r.get("messages")
                if not msgs:
                    dropped += 1
                    continue

                # 标准化role/content字段
                norm_msgs = []
                ok = True
                for m in msgs:
                    role = m.get("role")
                    content = m.get("content")
                    if role is None or content is None:
                        ok = False
                        break
                    norm_msgs.append({"role": str(role), "content": str(content)})
                if not ok or len(norm_msgs) < 2:
                    dropped += 1
                    continue

                if add_system_prompt:
                    norm_msgs = _add_system(norm_msgs, system_prompt)

                rec = {"task": task_name, "messages": norm_msgs}
                rec2 = clean_record(rec, cleaning_cfg)
                if rec2 is None:
                    dropped += 1
                    continue
                items.append(rec2)

        # 这里把UltraChat当作一个统一SFT任务：task=sft
        convert(train_ds, "sft_train")
        convert(eval_ds, "sft_eval")

    else:
        raise ValueError("你已选择用UltraChat200k，请把dataset.source设为hf并提供hf_name")

    # 去重（可选）
    if bool(dedup_cfg.get("enable", True)):
        bits = int(dedup_cfg.get("simhash_bits", 64))
        ham = int(dedup_cfg.get("hamming_threshold", 3))
        deduper = SimhashDeduper(bits=bits, hamming_threshold=ham)
        before = len(items)
        items = deduper.dedup(items)
        after = len(items)
    else:
        before = len(items)
        after = len(items)

    # 按task把train/eval拆开落盘
    train_items = [x for x in items if x["task"] == "sft_train"]
    eval_items = [x for x in items if x["task"] == "sft_eval"]

    train_path = os.path.join(out_ds_dir, "train.parquet")
    eval_path = os.path.join(out_ds_dir, "eval.parquet")

    pd.DataFrame(train_items).to_parquet(train_path, index=False)
    pd.DataFrame(eval_items).to_parquet(eval_path, index=False)

    write_dataset_report(
        report_path=report_path,
        train_path=train_path,
        eval_path=eval_path,
        dropped=dropped,
        dedup_before=before,
        dedup_after=after,
        cfg=cfg,
    )

    print(f"[OK] train={train_path}")
    print(f"[OK] eval={eval_path}")
    print(f"[OK] report={report_path}")


if __name__ == "__main__":
    main()
