#!/bin/bash
# 阶段 V：一致的选择网格评估（eval-only）。用法: bash run_final2.sh <tag> <job...>
# job ∈ trip1 bb1 nocalib1 static1 textonly1 unisrec1 seed2 seed3 cut0.6 cut0.8 gated:<W>:<s>
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; shift; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/v; mkdir -p $R
G="0,0.25,0.5,1,2,4,8,16"; WS="30,60,90,180"; SS="0.5,0.75,1,1.25,1.5,2"
base(){ echo "--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed $1 --time_cut_q $2"; }
ev(){ local name=$1 seed=$2 q=$3; shift 3
  [ -f $R/${tag}_${name}.npz ] || { echo "[$(date -u +%H:%M)] $tag $name"; python train.py --model sasrec $(base $seed $q) --epochs 15 --patience 4 --eval_only --pop_grid $G --pop_out $R/${tag}_${name}.npz "$@" > $R/${tag}_${name}.log 2>&1; }; }
for job in "$@"; do
  case $job in
    bbtrain)   [ -f ck/${tag}_vs_bb.pt ] || { echo "[$(date -u +%H:%M)] $tag bbtrain"; python train.py --model sasrec $(base 1 0.7) --epochs 25 --patience 5 --output ck/${tag}_vs_bb.pt --dump_hits $R/${tag}_bb_retrain.npz > $R/${tag}_bb_retrain.log 2>&1; } ;;
    trip1)     ev trip1 1 0.7 --output ck/${tag}_vs_bbtext.pt --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    bb1)       ev bb1 1 0.7 --output ck/${tag}_vs_bb.pt --pop_windows $WS ;;
    nocalib1)  ev nocalib1 1 0.7 --output ck/${tag}_vs_bbtext.pt --text_emb $TXT --pop_windows $WS ;;
    static1)   ev static1 1 0.7 --output ck/${tag}_vs_bbtext.pt --text_emb $TXT --cold_norm_align --pop_static --cold_scales $SS ;;
    textonly1) ev textonly1 1 0.7 --output ck/${tag}_textonly.pt --text_emb $TXT --text_only --pop_windows $WS ;;
    unisrec1)  ev unisrec1 1 0.7 --output ck/${tag}_unisrec.pt --text_emb $TXT --item_encoder unisrec --pop_windows $WS ;;
    seed*)     s=${job#seed}; ev trip_seed$s $s 0.7 --output ck/${tag}_seed${s}_bbtext.pt --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    cut*)      q=${job#cut}; ev trip_cut$q 1 $q --output ck/${tag}_cut${q}_bbtext.pt --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    gated:*)   IFS=: read _ W S <<< "$job"; python train.py --model deltagate-sasrec $(base 1 0.7) --epochs 15 --patience 4 --eval_only --backbone ck/${tag}_vs_bbtext.pt \
                 --text_emb $TXT --prior_mode trending --trend_strict --tc_counts_full --cold_norm_align --cold_norm_scale $S --pop_window_days $W --pop_grid $G \
                 --output ck/${tag}_vs_tvfixtext.pt --pop_out $R/${tag}_gated1.npz > $R/${tag}_gated1.log 2>&1 ;;
  esac
done
echo "[$(date -u +%H:%M)] $tag V DONE: $*"
