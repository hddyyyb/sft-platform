# Chinese Large Model SFT Engineering Project (QLoRA + vLLM)

> A fully reproducible end-to-end Chinese large model SFT engineering project, from data construction → efficient fine-tuning → system evaluation → online deployment, tailored for real-world production and research scenarios.

---

##  Project Background

With the widespread application of large language models (LLMs) in Chinese tasks, the core challenge in engineering and research is how to perform instruction fine-tuning (SFT) with low cost, high efficiency, evaluability, and deployability. This project focuses on this goal by building an engineered, modular, and scalable Chinese large model SFT platform, covering:

- Data cleaning and structured storage
- Parameter-efficient fine-tuning based on QLoRA
- Multi-task automatic evaluation and leaderboard aggregation
- High-performance online inference service based on vLLM


The project emphasizes engineering integrity, reproducibility, and comparative experimental capabilities, making it directly applicable as an algorithm engineering/LLM engineering project, research-based SFT baseline, or internal model fine-tuning template for enterprises.

---

##  Project Structure

```text
sft-platform/
├── data/
│   ├── raw/
│   ├── processed/
│   └── reports/
├── src/
│   ├── data/
│   ├── train/
│   ├── eval/
│   └── serve/
├── configs/
│   ├── data/
│   ├── train/
│   ├── eval/
│   └── serve/
├── scripts/
│   ├── data_build.sh
│   ├── train_qlora.sh
│   ├── eval_all.sh
│   └── serve_vllm.sh
├── run_card/
├── leaderboard/
├── reports/
└── README.md
```

---

##  Project Completion Standards

### 1 Data Construction
- Raw json/jsonl → Parquet
- Data cleaning, deduplication, field normalization
- Output data statistics report

### 2 Efficient Fine-tuning
- QLoRA / FP16
- Automatic logging of training configurations and metrics

### 3 Automatic Evaluation
- Classification / Summarization / Question Answering
- Unified Leaderboard

### 4 Online Deployment
- vLLM inference service
- OpenAI-style API

### 5 Engineering Comparative Experiments
- QLoRA vs FP16
- SDPA vs FlashAttention
- vLLM vs HF generate

---

## Quick Start

```bash
bash scripts/data_build.sh
bash scripts/train_qlora.sh
bash scripts/eval_all.sh
bash scripts/serve_vllm.sh
```

---


