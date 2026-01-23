# Run Card: qwen25_05b_qlora

## Metadata
- Start: 2026-01-16 14:40:12
- End: 2026-01-16 14:41:44
- Duration: 92.2s
- Output: outputs/runs/qwen25_05b_qlora
- Config: configs/train/qwen25_05b_qlora.yaml
- Overrides: []

## Git
- Commit: bfdb3f540b60dc6d070f839373c12e0c5959f995
- Branch: main
- Dirty: yes

## Environment
- python: Python 3.10.19
- torch: 2.4.1+cu121
- cuda_available: True
- cuda_version: 12.1
- gpu_count: 1
- gpus: ['NVIDIA GeForce RTX 2070 with Max-Q Design']

## Performance
- Max VRAM (GB): 2.0659470558166504
- Train tokens/s: 0.0

## Metrics
```json
{}
```

## Resolved Config Snapshot
```yaml
run:
  name: qwen25_05b_qlora
  output_dir: outputs/runs/qwen25_05b_qlora
  seed: 42
  log_every: 1
  save_every_steps: 50
  save_total_limit: 1
data:
  train_path: outputs/datasets/ultrachat_200k_sft/train.parquet
  eval_path: outputs/datasets/ultrachat_200k_sft/eval.parquet
  message_field: messages
  max_length: 512
  packing: false
  num_workers: 2
model:
  name_or_path: Qwen/Qwen2.5-0.5B-Instruct
  trust_remote_code: true
  torch_dtype: bfloat16
  attn_backend: sdpa
  gradient_checkpointing: false
qlora:
  enable: true
  bits: 4
  quant_type: nf4
  double_quant: true
  compute_dtype: bfloat16
  lora_r: 8
  lora_alpha: 16
  lora_dropout: 0.05
  target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
train:
  epochs: 1
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 2
  learning_rate: 0.0001
  warmup_ratio: 0.0
  lr_scheduler_type: cosine
  eval_steps: 20
  bf16: false
  fp16: true
  train: null
  per_device_eval_batch_size: 1

```
