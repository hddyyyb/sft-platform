#!/usr/bin/env bash
set -e              # 只要有一条命令出错，整个脚本立刻退出
python -m src.data.build_dataset --config configs/data/build.yaml

# python -m
# 含义
# 使用 模块方式 运行 Python 代码。
# python -m package.module
# 等价于：
# python path/to/package/module.py

# --config configs/data/build.yaml
# 向 Python 程序传入一个命令行参数：
# 配置文件路径 = configs/data/build.yaml