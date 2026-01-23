# 每次训练生成run_card.md
'''
Docstring for src.utils.run_card
建议run card包含哪些字段(面试官最爱看)
基础信息
run_name、开始时间/结束时间、耗时
git commit hash、分支名、dirty状态
config_path + overrides(CLI覆盖)
数据版本:dataset名、样本数、max_length、packing开关
模型:base model、dtype、attn_backend、gradient_checkpointing
训练:epochs、lr、batch、grad_accum、optimizer、scheduler
QLoRA:4bit/NF4/double_quant、LoRA r/alpha/dropout、target_modules
DeepSpeed:ZeRO stage、overlap_comm、offload设置
资源:GPU型号、GPU数、driver/cuda/torch版本
性能:max显存、平均tokens/s(训练)、step time
指标:分类acc/F1,摘要ROUGE,问答EM/F1
导出:是否merge LoRA、导出路径
产物路径:ckpt、adapter、logs、eval报告链接
'''

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from omegaconf import DictConfig, OmegaConf


def _cmd_out(cmd: str) -> str:
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def get_git_info() -> Dict[str, str]:
    return {
        "commit": _cmd_out("git rev-parse HEAD"),
        "branch": _cmd_out("git rev-parse --abbrev-ref HEAD"),
        "is_dirty": "yes" if _cmd_out("git status --porcelain") else "no",
    }


def get_env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": _cmd_out("python -V"),
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda or ""
        info["gpu_count"] = torch.cuda.device_count()
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


@dataclass
class RunCard:
    run_name: str
    output_dir: str
    start_time: float
    config_path: str
    overrides: list[str]

    # Filled during/after training
    end_time: Optional[float] = None
    max_vram_gb: Optional[float] = None
    train_tokens_per_s: Optional[float] = None
    metrics: Optional[Dict[str, Any]] = None

    def to_markdown(self, cfg: DictConfig) -> str:
        git = get_git_info()
        env = get_env_info()
        duration = (self.end_time - self.start_time) if self.end_time else None

        cfg_yaml = OmegaConf.to_yaml(cfg, resolve=True)

        lines = []
        lines.append(f"# Run Card: {self.run_name}")
        lines.append("")
        lines.append("## Metadata")
        lines.append(f"- Start: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.start_time))}")
        if self.end_time:
            lines.append(f"- End: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.end_time))}")
        if duration is not None:
            lines.append(f"- Duration: {duration:.1f}s")
        lines.append(f"- Output: {self.output_dir}")
        lines.append(f"- Config: {self.config_path}")
        lines.append(f"- Overrides: {self.overrides if self.overrides else '[]'}")
        lines.append("")
        lines.append("## Git")
        lines.append(f"- Commit: {git.get('commit','')}")
        lines.append(f"- Branch: {git.get('branch','')}")
        lines.append(f"- Dirty: {git.get('is_dirty','')}")
        lines.append("")
        lines.append("## Environment")
        for k, v in env.items():
            lines.append(f"- {k}: {v}")
        lines.append("")
        lines.append("## Performance")
        lines.append(f"- Max VRAM (GB): {self.max_vram_gb}")
        lines.append(f"- Train tokens/s: {self.train_tokens_per_s}")
        lines.append("")
        lines.append("## Metrics")
        lines.append(f"```json\n{self.metrics or {}}\n```")
        lines.append("")
        lines.append("## Resolved Config Snapshot")
        lines.append("```yaml")
        lines.append(cfg_yaml)
        lines.append("```")
        lines.append("")
        return "\n".join(lines)

    def save(self, cfg: DictConfig, filename: str = "run_card.md") -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_markdown(cfg))
        return path


def gpu_max_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    max_bytes = torch.cuda.max_memory_allocated()
    return float(max_bytes) / (1024 ** 3)
