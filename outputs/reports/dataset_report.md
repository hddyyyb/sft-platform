#DatasetReport

{
  "train": {
    "rows": 79,
    "tasks": {
      "sft_train": 79
    },
    "avg_chars": 4557.797468354431,
    "p95_chars": 9770.3
  },
  "eval": {
    "rows": 7,
    "tasks": {
      "sft_eval": 7
    },
    "avg_chars": 4710.857142857143,
    "p95_chars": 9463.499999999998
  },
  "dropped": 0,
  "dedup_before": 5500,
  "dedup_after": 86,
  "train_path": "outputs/datasets/ultrachat_200k_sft/train.parquet",
  "eval_path": "outputs/datasets/ultrachat_200k_sft/eval.parquet"
}