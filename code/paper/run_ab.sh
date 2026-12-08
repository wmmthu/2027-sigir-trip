#!/bin/bash
# 阶段 AB（PREREG 阶段 AB）。用法: bash run_ab.sh <tag> <job...>（顺序执行）
# job ∈ tronly2 tronly3 textcal2s textcal3s trips2 trips3 tripdec7 tripdec30reg
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; shift; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/ab; mkdir -p $R ck
G="0,0.25,0.5,1,2,4,8,16"; WS="7,14,30,60,90,180"; SS="0.5,0.75,1,1.25,1.5,2"; HS="7,14,30,60,90,180,365"
base(){ echo "--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed $1 --time_cut_q 0.7"; }
ev(){ local name=$1 ck=$2 seed=$3; shift 3
  [ -f $R/${tag}_${name}.npz ] || { echo "[$(date -u +%H:%M)] $tag eval $name"; python train.py --model sasrec $(base $seed) --epochs 15 --patience 4 --eval_only --output ck/${tag}_${ck}.pt --pop_grid $G --pop_out $R/${tag}_${name}.npz "$@" > $R/${tag}_${name}.log 2>&1; }; }
tr(){ local name=$1 seed=$2; shift 2   # 与 run_rev.sh 的 textonly 训练相同，只换种子
  grep -q "FINAL RESULTS" $R/${tag}_${name}.log 2>/dev/null || { echo "[$(date -u +%H:%M)] $tag train $name"; python train.py --model sasrec $(base $seed) --epochs 25 --patience 5 "$@" --output ck/${tag}_${name}.pt --dump_hits $R/${tag}_${name}.npz > $R/${tag}_${name}.log 2>&1; }; }
for job in "$@"; do
  case $job in
    tronly2|tronly3) s=${job#tronly}; tr textonly_seed${s} $s --text_emb $TXT --text_only ;;
    textcal2s|textcal3s) s=${job#textcal}; s=${s%s}; ev textcal_seed${s}s textonly_seed${s} $s --text_emb $TXT --text_only --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    trips2|trips3) s=${job#trips}; ev seed${s}_trips seed${s}_bbtext $s --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    tripdec7) ev tripdec7 vs_bbtext 1 --text_emb $TXT --cold_norm_align --pop_decays $HS --cold_scales $SS --pop_decay_block_days 7 ;;
    tripdec30reg) ev tripdec30reg vs_bbtext 1 --text_emb $TXT --cold_norm_align --pop_decays $HS --cold_scales $SS ;;  # 回归：须与阶段 X tripdec1 逐用户一致
  esac
done
echo "[$(date -u +%H:%M)] $tag AB DONE: $*"
