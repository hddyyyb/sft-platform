from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed,
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.utils.config import load_config, save_resolved_config, get_output_dir
from src.utils.run_card import RunCard, gpu_max_memory_gb


def _parse_args() -> Tuple[str, List[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args, unknown = parser.parse_known_args()

    overrides: List[str] = []
    for x in unknown:
        # 允许写成 --train.learning_rate=1e-4 或 train.learning_rate=1e-4
        overrides.append(x[2:] if x.startswith("--") else x)
    return args.config, overrides


def _set_attention_backend(model: torch.nn.Module, attn_backend: str) -> None:
    """
    尽量使用transformers统一开关：
    model.config.attn_implementation in {"eager","sdpa","flash_attention_2"}
    """
    if hasattr(model, "config") and hasattr(model.config, "attn_implementation"):
        if attn_backend in ("eager", "sdpa", "flash_attention_2"):
            model.config.attn_implementation = attn_backend

    # SDPA兜底开关(不同torch版本可能不完全生效，但不会影响训练)
    if attn_backend == "sdpa":
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass


def _build_tokenizer(model_name_or_path: str, trust_remote_code: bool = True):
    tok = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _messages_to_text(tokenizer, messages: List[Dict[str, str]]) -> str:
    """
    优先用apply_chat_template，保证LLaMA3/Qwen2等格式正确。
    """
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"[{role}]\n{content}\n")
        return "\n".join(parts)


def _tokenize_function(tokenizer, max_length: int, message_field: str):
    def _fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        texts = [_messages_to_text(tokenizer, msgs) for msgs in batch[message_field]]
        out = tokenizer(
            texts,
            max_length=max_length,
            truncation=True,
            padding=False,
            return_attention_mask=True,
        )
        # 最小实现：全监督labels=input_ids
        out["labels"] = out["input_ids"].copy()
        return out
    return _fn


@dataclass
class ThroughputState:
    start_time: float
    token_count: int = 0


class ThroughputCallback(TrainerCallback):
    """
    粗略统计训练tokens/s：累计每step input_ids token数。
    """
    def __init__(self):
        self.state = ThroughputState(start_time=time.time(), token_count=0)
        self.tokens_per_s: Optional[float] = None

    def on_step_end(self, args, state, control, **kwargs):
        inputs = kwargs.get("inputs", None)
        if inputs and "input_ids" in inputs:
            ids = inputs["input_ids"]
            if isinstance(ids, torch.Tensor):
                self.state.token_count += int(ids.numel())
        elapsed = time.time() - self.state.start_time
        if elapsed > 0:
            self.tokens_per_s = self.state.token_count / elapsed


import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

def _load_model(cfg, tokenizer):
    mcfg = cfg["model"]
    qcfg = cfg.get("qlora", {})

    name_or_path = mcfg["name_or_path"]
    trust_remote_code = bool(mcfg.get("trust_remote_code", True))

    # dtype（Qwen2.5-0.5B一般fp16/bf16都行；不确定bf16就用fp16）
    dtype_str = str(mcfg.get("torch_dtype", "float16")).lower()
    torch_dtype = torch.bfloat16 if dtype_str in ["bf16", "bfloat16"] else torch.float16

    if bool(qcfg.get("enable", False)):
        compute_dtype_str = str(qcfg.get("compute_dtype", "float16")).lower()
        compute_dtype = torch.bfloat16 if compute_dtype_str in ["bf16", "bfloat16"] else torch.float16

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(qcfg.get("quant_type", "nf4")),
            bnb_4bit_use_double_quant=bool(qcfg.get("double_quant", True)),
            bnb_4bit_compute_dtype=compute_dtype,
        )

        # 关键：单卡固定到GPU0，不要让它auto-dispatch
        model = AutoModelForCausalLM.from_pretrained(
            name_or_path,
            trust_remote_code=trust_remote_code,
            quantization_config=bnb_cfg,
            device_map={"": 0},
        )
        return model

    # 非量化
    model = AutoModelForCausalLM.from_pretrained(
        name_or_path,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch_dtype,
    )
    return model




def main():
    config_path, overrides = _parse_args()
    bundle = load_config(config_path, overrides=overrides, resolve=True)
    cfg = bundle.cfg

    set_seed(int(cfg.run.seed))
    output_dir = get_output_dir(cfg)
    os.makedirs(output_dir, exist_ok=True)

    save_resolved_config(cfg, os.path.join(output_dir, "config_resolved.yaml"))

    run_card = RunCard(
        run_name=str(cfg.run.name),
        output_dir=output_dir,
        start_time=time.time(),
        config_path=bundle.config_path,
        overrides=bundle.overrides,
    )

    tokenizer = _build_tokenizer(
        str(cfg.model.name_or_path),
        trust_remote_code=bool(getattr(cfg.model, "trust_remote_code", True)),
    )

    train_path = str(cfg.data.train_path)
    eval_path = str(cfg.data.eval_path)
    message_field = str(cfg.data.message_field)
    max_length = int(cfg.data.max_length)
    num_workers = int(getattr(cfg.data, "num_workers", 4))

    train_ds = load_dataset("parquet", data_files=train_path, split="train")
    eval_ds = load_dataset("parquet", data_files=eval_path, split="train")

    tokenize_fn = _tokenize_function(tokenizer, max_length=max_length, message_field=message_field)

    train_ds = train_ds.map(tokenize_fn, batched=True, num_proc=num_workers, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(tokenize_fn, batched=True, num_proc=num_workers, remove_columns=eval_ds.column_names)

    model = _load_model(cfg, tokenizer)

    if bool(cfg.qlora.enable):
        model = prepare_model_for_kbit_training(model)
        lcfg = LoraConfig(
            r=int(cfg.qlora.lora_r),
            lora_alpha=int(cfg.qlora.lora_alpha),
            lora_dropout=float(cfg.qlora.lora_dropout),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(cfg.qlora.target_modules),
        )
        model = get_peft_model(model, lcfg)
        model.print_trainable_parameters()



    # 保险：量化模型不允许.to()
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        # 禁止任何外部再做device placement
        model._hf_peft_config_loaded = True  # 避免某些流程重复prepare（可选）



    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=float(cfg.train.epochs),
        per_device_train_batch_size=int(cfg.train.per_device_train_batch_size),
        gradient_accumulation_steps=int(cfg.train.gradient_accumulation_steps),
        learning_rate=float(cfg.train.learning_rate),
        logging_steps=int(getattr(cfg.train, "logging_steps", 10)),
        save_steps=int(getattr(cfg.run, "save_every_steps", 500)),
        save_total_limit=int(getattr(cfg.run, "save_total_limit", 1)),
        fp16=bool(getattr(cfg.train, "fp16", True)),
        bf16=bool(getattr(cfg.train, "bf16", False)),
    )



    def data_collator(features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = tokenizer.pad(features, padding=True, return_tensors="pt")
        if "labels" in batch:
            labels = batch["labels"].clone()
            labels[batch["attention_mask"] == 0] = -100
            batch["labels"] = labels
        return batch

    tp_cb = ThroughputCallback()

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[tp_cb],
    )

    trainer.train()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    run_card.end_time = time.time()
    run_card.max_vram_gb = gpu_max_memory_gb()
    run_card.train_tokens_per_s = tp_cb.tokens_per_s

    final_dir = os.path.join(output_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    try:
        trainer.model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
    except Exception:
        pass

    metrics = {}
    try:
        metrics = trainer.evaluate()
    except Exception:
        metrics = {}

    run_card.metrics = metrics
    run_card.save(cfg)

    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
