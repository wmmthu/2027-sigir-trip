#!/bin/bash
# 阶段 R 补充实验。用法: bash run_rev.sh <tag> <job...>；job ∈ seed2 seed3 cut0.6 cut0.8 textonly unisrec drop0.1 drop0.5 calib window
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; shift; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/rev; mkdir -p $R ck
G="0,0.25,0.5,1,2,4,8,16"
base(){ echo "--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed $1 --time_cut_q $2"; }
ok(){ [ -f "$1" ] && grep -q "FINAL RESULTS" "$1" 2>/dev/null; }
tr(){ local name=$1 seed=$2 q=$3; shift 3   # 训练 backbone
  ok $R/${tag}_${name}.log || { echo "[$(date -u +%H:%M)] $tag train $name"; python train.py --model sasrec $(base $seed $q) --epochs 25 --patience 5 "$@" --output ck/${tag}_${name}.pt --dump_hits $R/${tag}_${name}.npz > $R/${tag}_${name}.log 2>&1; }; }
ev(){ local name=$1 ck=$2 seed=$3 q=$4; shift 4  # 热门项网格评估
  [ -f $R/${tag}_${name}_pop.npz ] || { echo "[$(date -u +%H:%M)] $tag eval $name"; python train.py --model sasrec $(base $seed $q) --epochs 15 --patience 4 --eval_only --output ck/${tag}_${ck}.pt --pop_grid $G --pop_out $R/${tag}_${name}_pop.npz "$@" > $R/${tag}_${name}_pop.log 2>&1; }; }
for job in "$@"; do
  case $job in
    seed*) s=${job#seed}; tr seed${s}_bb $s 0.7; ev seed${s}_bb seed${s}_bb $s 0.7
           tr seed${s}_bbtext $s 0.7 --text_emb $TXT; ev seed${s}_trip seed${s}_bbtext $s 0.7 --text_emb $TXT --cold_norm_align ;;
    cut*)  q=${job#cut}; tr cut${q}_bb 1 $q; ev cut${q}_bb cut${q}_bb 1 $q
           tr cut${q}_bbtext 1 $q --text_emb $TXT; ev cut${q}_trip cut${q}_bbtext 1 $q --text_emb $TXT --cold_norm_align ;;
    textonly) tr textonly 1 0.7 --text_emb $TXT --text_only; ev textonly textonly 1 0.7 --text_emb $TXT --text_only ;;
    unisrec)  tr unisrec 1 0.7 --text_emb $TXT --item_encoder unisrec; ev unisrec unisrec 1 0.7 --text_emb $TXT --item_encoder unisrec ;;
    drop*) p=${job#drop}; tr drop${p} 1 0.7 --text_emb $TXT --id_dropout $p; ev drop${p}_trip drop${p} 1 0.7 --text_emb $TXT --cold_norm_align ;;
    calib) ev calib_median vs_bbtext 1 0.7 --text_emb $TXT --cold_norm_align --cold_norm_target median
           for sc in 0.5 0.75 1.25 1.5 2; do ev calib_s${sc} vs_bbtext 1 0.7 --text_emb $TXT --cold_norm_align --cold_norm_scale $sc; done ;;
    window) for wd in 30 60 180; do ev win${wd} vs_bbtext 1 0.7 --text_emb $TXT --cold_norm_align --pop_window_days $wd; done ;;
  esac
done
echo "[$(date -u +%H:%M)] $tag REV DONE: $*"
