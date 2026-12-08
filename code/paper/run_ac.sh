#!/bin/bash
# 阶段 AC（PREREG 阶段 AC）。用法: bash run_ac.sh <tag> <job...>（顺序执行）
# job ∈ trtext textcal1s regz tripsrank tripsfull tripdec7 textdec7
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; shift; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; EV=/root/data/events_${tag}.npz; R=/root/ac; mkdir -p $R ck
G="0,0.25,0.5,1,2,4,8,16"; WS="7,14,30,60,90,180"; SS="0.5,0.75,1,1.25,1.5,2"; HS="7,14,30,60,90,180,365"
base(){ echo "--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed 1 --time_cut_q 0.7"; }
ev(){ local name=$1 ck=$2; shift 2
  [ -f $R/${tag}_${name}.npz ] || { echo "[$(date -u +%H:%M)] $tag eval $name"; python train.py --model sasrec $(base) --epochs 15 --patience 4 --eval_only --output ck/${tag}_${ck}.pt --pop_grid $G --pop_out $R/${tag}_${name}.npz "$@" > $R/${tag}_${name}.log 2>&1; }; }
tr(){ local name=$1; shift   # 与 run_rev.sh 的 textonly 训练相同
  grep -q "FINAL RESULTS" $R/${tag}_${name}.log 2>/dev/null || { echo "[$(date -u +%H:%M)] $tag train $name"; python train.py --model sasrec $(base) --epochs 25 --patience 5 "$@" --output ck/${tag}_${name}.pt --dump_hits $R/${tag}_${name}.npz > $R/${tag}_${name}.log 2>&1; }; }
TS="--text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS"
for job in "$@"; do
  case $job in
    trtext)    tr textonly --text_emb $TXT --text_only ;;
    textcal1s) ev textcal1s textonly $TS --text_only ;;
    regz)      ev tripshort_reg vs_bbtext $TS ;;                      # 回归：须与阶段 Z tripshort 逐用户一致
    tripsrank) ev tripshort_rank vs_bbtext $TS --dump_rank ;;          # AC-4(i) 并列
    tripsfull) ev tripshort_full vs_bbtext $TS --pop_events $EV ;;     # AC-4(ii) 完整事件流
    tripsfullfix) ev tripshort_fullfix vs_bbtext $TS --pop_events $EV ;;   # 阶段 AD-1：PATCHAD1 修复后的完整事件流
    regz2)     ev tripshort_reg2 vs_bbtext $TS ;;                          # 阶段 AD-1 回归：修复后默认参数仍与阶段 Z 一致
    tripdec7)  ev tripdec7 vs_bbtext --text_emb $TXT --cold_norm_align --pop_decays $HS --cold_scales $SS --pop_decay_block_days 7 ;;
    textdec7)  ev textdec7 textonly --text_emb $TXT --text_only --cold_norm_align --pop_decays $HS --cold_scales $SS --pop_decay_block_days 7 ;;
  esac
done
echo "[$(date -u +%H:%M)] $tag AC DONE: $*"
