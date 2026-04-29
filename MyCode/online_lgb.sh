#!/usr/bin/env bash
set -e

time=$(date "+%Y-%m-%d-%H:%M:%S")

echo "LGB 全量训练并预测..."
python rank_lgb.py \
  --mode online \
  --num_leaves 64 \
  --max_depth 10 \
  --learning_rate 0.05 \
  --n_estimators 10000 \
  --subsample 0.8 \
  --feature_fraction 0.8 \
  --reg_alpha 0.5 \
  --reg_lambda 0.5 \
  --verbose_eval 100 \
  --logfile "${time}.log"

echo "完成"