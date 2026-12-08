#!/bin/bash
# 阶段 X（评审 09 补充基线，PREREG 阶段 X）。用法: bash run_x.sh <tag> <job...>
# job ∈ reg1 knn1 dntrain dn1 dncal1 tripdec1 textcal1 unical1 rawz1 logn1
#  - X-1 knn1：非参数文本检索 + 热门项（选 L、w）
#  - X-2 dntrain/dn1/dncal1：DropoutNet 风格编码器（ID dropout 0.5），+pop 不校准 / +校准
#  - X-3 tripdec1：TRIP 的热门项换成衰减计数（h 网格，选 h、s、w）；DecayPop 基线在本机 CPU 算（decaypop_x.py）
#  - X-4 textcal1/unical1：纯文本 / UniSRec 风格 + 校准 + pop（不校准版本用阶段 V 的 textonly1/unisrec1）
#  - X-5 rawz1/logn1：热门分形式 z(c)、log(1+c)
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; shift; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/x; mkdir -p $R ck
G="0,0.25,0.5,1,2,4,8,16"; WS="30,60,90,180"; SS="0.5,0.75,1,1.25,1.5,2"; HS="7,14,30,60,90,180,365"
base(){ echo "--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed 1 --time_cut_q 0.7"; }
tr(){ local m=$1 ck=$2; shift 2
  grep -q "Model saved" $R/${tag}_${ck}_train.log 2>/dev/null || { echo "[$(date -u +%H:%M)] $tag train $ck"; python train.py --model $m $(base) --epochs 25 --patience 5 --output ck/${tag}_${ck}.pt --dump_hits $R/${tag}_${ck}_train.npz "$@" > $R/${tag}_${ck}_train.log 2>&1; }; }
ev(){ local name=$1 m=$2 ck=$3; shift 3
  [ -f $R/${tag}_${name}.npz ] || { echo "[$(date -u +%H:%M)] $tag eval $name"; python train.py --model $m $(base) --epochs 15 --patience 4 --eval_only --output ck/${tag}_${ck}.pt --pop_grid $G --pop_out $R/${tag}_${name}.npz "$@" > $R/${tag}_${name}.log 2>&1; }; }
DN="--text_emb $TXT --item_encoder dropoutnet --id_dropout 0.5"
for job in "$@"; do
  case $job in
    reg1)     ev reg_trip1 sasrec vs_bbtext --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS ;;  # 回归：须与阶段 W trip1 逐用户一致
    knn1)     ev knn1 sasrec none --textknn_emb $TXT --pop_windows $WS ;;
    dntrain)  tr sasrec dn $DN ;;
    dn1)      ev dn1 sasrec dn $DN --pop_windows $WS ;;
    dncal1)   ev dncal1 sasrec dn $DN --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    tripdec1) ev tripdec1 sasrec vs_bbtext --text_emb $TXT --cold_norm_align --pop_decays $HS --cold_scales $SS ;;
    textcal1) ev textcal1 sasrec textonly --text_emb $TXT --text_only --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    unical1)  ev unical1 sasrec unisrec --text_emb $TXT --item_encoder unisrec --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    rawz1)    ev rawz1 sasrec vs_bbtext --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS --pop_form rawz ;;
    logn1)    ev logn1 sasrec vs_bbtext --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS --pop_form log ;;
  esac
done
echo "[$(date -u +%H:%M)] $tag X DONE: $*"
