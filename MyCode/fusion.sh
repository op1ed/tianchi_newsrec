set -e

time=$(date "+%Y-%m-%d-%H-%M-%S")

echo "开始网格搜索融合权重..."

for w2v in 0.1; do
  for swing in 0.1; do
    for itemcf in 1.4 1.5 1.6; do
      for binetwork in 1.8, 2.0; do
        echo "testing weights: w2v=${w2v}, swing=${swing}, itemcf=${itemcf}, binetwork=${binetwork}"

        python recall.py \
          --mode valid \
          --channels w2v,swing,itemcf,binetwork \
          --weights w2v:${w2v},swing:${swing},itemcf:${itemcf},binetwork:${binetwork} \
          --norm_method zscore \
          --recall_num 200 \
          --logfile "fusion_valid_${time}_w2v${w2v}_swing${swing}_itemcf${itemcf}_binetwork${binetwork}.log"
      done
    done
  done
done

