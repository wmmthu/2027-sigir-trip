#!/bin/bash
# 阶段 P：近期热门分数项网格评估（eval_only，val+报告两半边）。ckpt 预先上传到 /root/DeltaGate/ck/。
# 用法: bash run_pop.sh <tag> ；完成 touch /root/POP_DONE_<tag>
set -u; cd /root/DeltaGate
tag=$1; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/pop; mkdir -p $R
G="0,0.25,0.5,1,2,4,8,16"
C="--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --seed 1 --time_cut_q 0.7 --val_split"
if [ ! -f ck/${tag}_vs_bb.pt ]; then   # Kindle: 纯 ID backbone 重训(同阶段 F 协议)
  echo "[$(date -u +%H:%M)] $tag retrain bb"
  python train.py --model sasrec $C --epochs 25 --patience 5 --output ck/${tag}_vs_bb.pt --dump_hits $R/${tag}_vs_bb_retrain.npz > $R/${tag}_vs_bb_retrain.log 2>&1
fi
ev(){ local name=$1; shift; echo "[$(date -u +%H:%M)] $tag $name"
  python train.py "$@" $C --epochs 15 --patience 4 --eval_only --pop_out $R/${tag}_pop_${name}.npz > $R/${tag}_pop_${name}.log 2>&1; }
BBT="--text_emb $TXT --backbone ck/${tag}_vs_bbtext.pt --model deltagate-sasrec --prior_mode trending --trend_strict --tc_counts_full --cold_norm_align"
ev trip        $BBT --output ck/${tag}_vs_tvfixtext.pt --pop_grid $G
ev bbtextalign --text_emb $TXT --model sasrec --output ck/${tag}_vs_bbtext.pt --cold_norm_align --pop_grid $G
ev bb          --model sasrec --output ck/${tag}_vs_bb.pt --pop_grid $G
ev tripT       $BBT --output ck/${tag}_vs_tvfixtextalignT.pt --pop_grid 0
echo "[$(date -u +%H:%M)] $tag POP DONE"; touch /root/POP_DONE_$tag
