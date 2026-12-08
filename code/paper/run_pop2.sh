#!/bin/bash
# 阶段 P2 补充消融：(a) 不校准 + 窗口热门；(b) 校准 + 静态热门。完成 touch /root/POP2_DONE_<tag>
set -u; cd /root/DeltaGate
tag=$1; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/pop; mkdir -p $R
G="0,0.25,0.5,1,2,4,8,16"
C="--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --seed 1 --time_cut_q 0.7 --val_split"
ev(){ local name=$1; shift; echo "[$(date -u +%H:%M)] $tag $name"
  python train.py "$@" $C --epochs 15 --patience 4 --eval_only --pop_out $R/${tag}_pop_${name}.npz > $R/${tag}_pop_${name}.log 2>&1; }
ev bbtext            --text_emb $TXT --model sasrec --output ck/${tag}_vs_bbtext.pt --pop_grid $G
ev bbtextalignstatic --text_emb $TXT --model sasrec --output ck/${tag}_vs_bbtext.pt --cold_norm_align --pop_static --pop_grid $G
echo "[$(date -u +%H:%M)] $tag POP2 DONE"; touch /root/POP2_DONE_$tag
