#!/usr/bin/env bash
set -e

time=$(date "+%Y-%m-%d-%H:%M:%S")

echo "处理数据..."
python data.py --mode valid --logfile "${time}.log"

echo "itemcf 召回..."
python recall_itemcf.py --mode valid --topk 300 --recent_k 2 --recall_num 180 --logfile "${time}.log"

echo "binetwork 召回..."
python recall_binetwork.py --mode valid --topk 150 --recent_k 1 --recall_num 200 --logfile "${time}.log"

# echo "swing 召回..."
# python recall_swing.py --mode valid --alpha 5.0 --topk 120 --recent_k 2 --recall_num 100 --logfile "${time}.log"

echo "Word2Vec 召回..."
rm -rf ../user_data/model
python recall_w2v.py --mode valid --recent_k 3 --annoy_topk 150 --recall_num 50 --annoy_n_trees 100 --vector_size 16 --retrieve_method hnsw --logfile "${time}.log"

echo "召回合并..."
python recall.py \
  --mode valid \
  --channels w2v,itemcf,binetwork \
  --weights w2v:0.1,itemcf:1.6,binetwork:2.0 \
  --norm_method zscore \
  --recall_num 200 \
  --logfile "${time}.log"

echo "特征工程..."
# python rank_feature.py --mode valid --logfile "${time}.log"
python rank_feature.py --sim_channels itemcf,binetwork,w2v --mode valid --logfile "${time}.log"


echo "完成"