#!/usr/bin/env bash




set -euo pipefail

CFG=${1:-configs/train/qwen25_05b_qlora.yaml}

echo "[train_qlora] cfg=${CFG}"
python -m src.train.run --config "${CFG}"



