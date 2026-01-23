#!/usr/bin/env bash
set -e

RUN_DIR=${1:-outputs/runs/debug_tiny}
REPORT_DIR=${2:-outputs/reports/$(basename ${RUN_DIR})}

mkdir -p "${REPORT_DIR}"

# 约定：src.eval.run读取--config里的数据与模型/adapter路径，
# 并把结果写到--out指定的json文件
python -m src.eval.run --config configs/eval/cls.yaml --run_dir "${RUN_DIR}" --out "${REPORT_DIR}/cls.json"
python -m src.eval.run --config configs/eval/qa.yaml  --run_dir "${RUN_DIR}" --out "${REPORT_DIR}/qa.json"
python -m src.eval.run --config configs/eval/sum.yaml --run_dir "${RUN_DIR}" --out "${REPORT_DIR}/sum.json"

# 汇总(你在src/eval/run.py里实现这个入口即可)
python -m src.eval.run --aggregate "${REPORT_DIR}" --out "${REPORT_DIR}/leaderboard.json"

echo "OK: reports saved to ${REPORT_DIR}"
