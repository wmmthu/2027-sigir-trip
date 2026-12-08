#!/bin/bash
# 阶段 Z（PREREG 阶段 Z）：TRIP-short = trip1 的参数 + 窗口网格 {7,14,30,60,90,180}。用法: bash run_z.sh <tag...>（顺序执行，避免内存不足）
set -u; cd /root/DeltaGate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; R=/root/z; mkdir -p $R
G="0,0.25,0.5,1,2,4,8,16"; WS="7,14,30,60,90,180"; SS="0.5,0.75,1,1.25,1.5,2"
for tag in "$@"; do
  [ -f $R/${tag}_tripshort.npz ] && continue
  echo "[$(date -u +%H:%M)] $tag tripshort"
  python train.py --model sasrec --data /root/data/amazon_${tag}_processed.pkl --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed 1 --time_cut_q 0.7 \
    --epochs 15 --patience 4 --eval_only --output ck/${tag}_vs_bbtext.pt --pop_grid $G --pop_out $R/${tag}_tripshort.npz \
    --text_emb /root/data/text_${tag}.npy --cold_norm_align --pop_windows $WS --cold_scales $SS > $R/${tag}_tripshort.log 2>&1
done
echo "[$(date -u +%H:%M)] Z DONE: $*"
