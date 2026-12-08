#!/bin/bash
# 阶段 W（评审 08 补充实验，PREREG 阶段 W）。用法: bash run_w.sh <tag> <job...>
# job ∈ bbtrain texttrain trip1 bb1 nocalib1 static1 median1 drop0.1 drop0.5 grubb grutext grutrip1 grubb1
#  - W-A 新类目: bbtrain texttrain trip1 bb1 nocalib1 static1
#  - W-B 指标: trip1 bb1（--dump_rank 导出目标名次）
#  - W-C 校准: median1（中位数目标 × s）
#  - W-D GRU4Rec: grubb grutext grutrip1 grubb1
#  - W-E ID dropout: drop0.1 drop0.5（阶段 R 已训练的混合 backbone）
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; shift; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/w; mkdir -p $R ck
G="0,0.25,0.5,1,2,4,8,16"; WS="30,60,90,180"; SS="0.5,0.75,1,1.25,1.5,2"
base(){ echo "--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed 1 --time_cut_q 0.7"; }
# 训练（25 轮、patience 5、val 半边选 checkpoint）；已有完整日志则跳过
tr(){ local m=$1 ck=$2; shift 2
  grep -q "Model saved" $R/${tag}_${ck}_train.log 2>/dev/null || { echo "[$(date -u +%H:%M)] $tag train $ck"; python train.py --model $m $(base) --epochs 25 --patience 5 --output ck/${tag}_${ck}.pt --dump_hits $R/${tag}_${ck}_train.npz "$@" > $R/${tag}_${ck}_train.log 2>&1; }; }
# eval-only 网格（L × s × w），结果 npz 已存在则跳过
ev(){ local name=$1 m=$2 ck=$3; shift 3
  [ -f $R/${tag}_${name}.npz ] || { echo "[$(date -u +%H:%M)] $tag eval $name"; python train.py --model $m $(base) --epochs 15 --patience 4 --eval_only --output ck/${tag}_${ck}.pt --pop_grid $G --pop_out $R/${tag}_${name}.npz "$@" > $R/${tag}_${name}.log 2>&1; }; }
for job in "$@"; do
  case $job in
    bbtrain)   tr sasrec vs_bb ;;
    texttrain) tr sasrec vs_bbtext --text_emb $TXT ;;
    trip1)     ev trip1 sasrec vs_bbtext --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS --dump_rank ;;
    bb1)       ev bb1 sasrec vs_bb --pop_windows $WS --dump_rank ;;
    nocalib1)  ev nocalib1 sasrec vs_bbtext --text_emb $TXT --pop_windows $WS ;;
    static1)   ev static1 sasrec vs_bbtext --text_emb $TXT --cold_norm_align --pop_static --cold_scales $SS ;;
    median1)   ev median1 sasrec vs_bbtext --text_emb $TXT --cold_norm_align --cold_norm_target median --pop_windows $WS --cold_scales $SS ;;
    drop*)     p=${job#drop}; ev drop${p}_trip sasrec drop${p} --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS ;;
    grubb)     tr gru4rec gru_bb ;;
    grutext)   tr gru4rec gru_bbtext --text_emb $TXT ;;
    grutrip1)  ev grutrip1 gru4rec gru_bbtext --text_emb $TXT --cold_norm_align --pop_windows $WS --cold_scales $SS --dump_rank ;;
    grubb1)    ev grubb1 gru4rec gru_bb --pop_windows $WS --dump_rank ;;
  esac
done
echo "[$(date -u +%H:%M)] $tag W DONE: $*"
