# 读取yaml+覆盖(支持CLI)

# pip install pyyaml omegaconf

'''
Docstring for src.utils.config
2.2 代码：支持

读取yaml
${a.b.c}引用解析
CLI覆盖: key=value / a.b.c=123 / train.lr=2e-4
自动保存最终配置快照到output_dir/config_resolved.yaml
'''

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from omegaconf import OmegaConf, DictConfig


_ENV_PATTERN = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _resolve_env_interpolations(cfg: DictConfig) -> DictConfig:
    """
    Support ${env:VAR} or ${env:VAR:default}.
    OmegaConf has env interpolation, but we keep this explicit and predictable.
    """
    def _replace_env(value: str) -> str:
        def _repl(match: re.Match) -> str:
            var = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var, default)
        return _ENV_PATTERN.sub(_repl, value)

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return _replace_env(node)
        if isinstance(node, list):
            return [_walk(x) for x in node]
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        return node

    plain = OmegaConf.to_container(cfg, resolve=False)
    plain = _walk(plain)
    return OmegaConf.create(plain)


@dataclass
class ConfigBundle:
    cfg: DictConfig
    config_path: str
    overrides: List[str]


def load_config(
    config_path: str,
    overrides: Optional[Sequence[str]] = None,
    resolve: bool = True,
) -> ConfigBundle:
    """
    Load yaml config with:
    - ${...} interpolation (OmegaConf native)
    - ${env:VAR[:default]} interpolation
    - CLI overrides (dotlist): ["train.learning_rate=2e-4", "model.attn_backend=sdpa"]
    """
    overrides = list(overrides or [])

    base = OmegaConf.load(config_path)
    base = _resolve_env_interpolations(base)

    if overrides:
        dot = OmegaConf.from_dotlist(list(overrides))
        cfg = OmegaConf.merge(base, dot)
    else:
        cfg = base

    if resolve:
        # This resolves ${run.name} etc.
        OmegaConf.resolve(cfg)

    return ConfigBundle(cfg=cfg, config_path=config_path, overrides=overrides)


def save_resolved_config(cfg: DictConfig, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    OmegaConf.save(cfg, output_path)


def as_dict(cfg: DictConfig, resolve: bool = True) -> Dict[str, Any]:
    return OmegaConf.to_container(cfg, resolve=resolve)  # type: ignore


def get_output_dir(cfg: DictConfig) -> str:
    """
    Convention: cfg.run.output_dir is required.
    """
    if "run" not in cfg or "output_dir" not in cfg.run:
        raise ValueError("Missing required config field: run.output_dir")
    return str(cfg.run.output_dir)
