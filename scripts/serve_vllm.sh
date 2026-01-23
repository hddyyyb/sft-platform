#!/usr/bin/env bash
set -e
python -m src.serve.vllm_server --config configs/serve/vllm_openai.yaml
