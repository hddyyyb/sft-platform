# 中文大模型SFT工程项目（QLoRA + vLLM）

> 一个从**数据构建 → 高效微调 → 系统评测 → 在线部署**全流程可复现的中文大模型SFT工程项目，面向真实生产与研究场景。

---

## 📌 项目背景

随着大语言模型（LLMs）在中文任务中的广泛应用，如何低成本、高效率、可评测、可部署地完成指令微调（SFT）成为工程与研究中的核心问题。本项目围绕这一目标，构建了一个工程化、模块化、可扩展的中文大模型SFT平台，覆盖：

- 数据清洗与结构化存储
- 基于QLoRA的参数高效微调
- 多任务自动评测与榜单汇总
- 基于vLLM的高性能在线推理服务

项目强调工程完整性、可复现性与对比实验能力，可直接作为算法工程 / LLM工程岗位项目、研究型SFT基线或企业内部模型微调模板。

---

## 🧱 项目整体结构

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

## 🎯 项目完成标准

### 1️⃣ 数据构建
- 原始json/jsonl → Parquet
- 清洗、去重、字段规范化
- 输出数据统计报告

### 2️⃣ 高效微调
- QLoRA / FP16
- 自动记录训练配置与指标

### 3️⃣ 自动评测
- 分类 / 摘要 / 问答
- 统一Leaderboard

### 4️⃣ 在线部署
- vLLM推理服务
- OpenAI风格API

### 5️⃣ 工程对比实验
- QLoRA vs FP16
- SDPA vs FlashAttention
- vLLM vs HF generate

---

## 🚀 快速开始

```bash
bash scripts/data_build.sh
bash scripts/train_qlora.sh
bash scripts/eval_all.sh
bash scripts/serve_vllm.sh
```

---

## 📄 License
MIT License
