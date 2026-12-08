#!/bin/bash
# 阶段 AA（第 11 轮评审补充，PREREG 阶段 AA）。用法: bash run_aa.sh <tag> <job...>（顺序执行，单流，避免内存不足）
# 与阶段 X/W 同名作业参数相同，只把窗口网格换成扩大网格 {7,14,30,60,90,180}。
# job ∈ knn1s dn1s textcal1s unical1s nocalib1s seed2s seed3s cut0.6s cut0.8s
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; shift; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/aa; mkdir -p $R ck
G="0,0.25,0.5,1,2,4,8,16"; WS="7,14,30,60,90,180"; SS="0.5,0.75,1,1.25,1.5,2"
base(){ echo "--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed $1 --time_cut_q $2"; }
ev(){ local name=$1 m=$2 ck=$3 seed=$4 q=$5; shift 5
  [ -f $R/${tag}_${name}.npz ] || { echo "[$(date -u +%H:%M)] $tag eval $name"; python train.py --model $m $(base $seed $q) --epochs 15 --patience 4 --eval_only --output ck/${tag}_${ck}.pt --pop_grid $G --pop_out $R/${tag}_${name}.npz "$@" > $R/${tag}_${name}.log 2>&1; }; }
DN="--text_emb $TXT --item_encoder dropoutnet --id_dropout 0.5"
for job in "$@"; do
  case $job in
    knn1s)     ev knn1s sasrec none 1 0.7 --textknn_emb $TXT --pop_windows $WS ;;
    dn1s)      ev dn1s sasrec dn 1 0.7 $DN --pop_windows $WS ;;
    textcal1s) ev textcal1s sasrec textonly 1 0.7 --text_emb $TXT --text_only --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    unical1s)  ev unical1s sasrec unisrec 1 0.7 --text_emb $TXT --item_encoder unisrec --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    nocalib1s) ev nocalib1s sasrec vs_bbtext 1 0.7 --text_emb $TXT --pop_windows $WS ;;
    seed2s|seed3s) s=${job#seed}; s=${s%s}; ev seed${s}_trips sasrec seed${s}_bbtext $s 0.7 --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    cut0.6s|cut0.8s) q=${job#cut}; q=${q%s}; ev cut${q}_trips sasrec cut${q}_bbtext 1 $q --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
  esac
done
echo "[$(date -u +%H:%M)] $tag AA DONE: $*"
