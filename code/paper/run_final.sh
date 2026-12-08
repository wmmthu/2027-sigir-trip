#!/bin/bash
# 阶段 F（PREREG）：故事线 A 定稿实验。修正版全局时间切分 + val-split（val 半边选 checkpoint/早停，报告半边导出）。
# 臂(删除融合): bb / dgzero / static / tvfix × {纯ID, +文本, +文本+对齐(eval_only)}
# 顺序: 纯 ID 4 臂 → 等文本 .npy 落地 → 文本 4 臂 → 对齐 4 个 eval。完成后 touch /root/FINAL_DONE。
# 用法: bash run_final.sh <tag> <id|text|all>   (数据 /root/data/amazon_<tag>_processed.pkl, 文本 /root/data/text_<tag>.npy)
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; MODE=${2:-all}; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy
R=/root/final; mkdir -p $R ck
C="--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --seed 1 --time_cut_q 0.7 --val_split"
BBE="--epochs 25 --patience 5"; PLE="--epochs 15 --patience 4"
ok(){ [ -f "$1" ] && grep -q "FINAL RESULTS" "$1" 2>/dev/null; }
run(){ local name=$1; shift
  ok $R/$name.log && [ -f $R/$name.npz ] && return
  echo "[$(date -u +%H:%M)] $name"
  python train.py "$@" $C --dump_hits $R/$name.npz > $R/$name.log 2>&1
}
arms(){ local sfx=$1 X=$2   # sfx: "" 或 "text"
  local BB="$X --backbone ck/${tag}_vs_bb${sfx}.pt --model deltagate-sasrec $PLE"
  run ${tag}_vs_bb${sfx}     $X --model sasrec $BBE --output ck/${tag}_vs_bb${sfx}.pt
  run ${tag}_vs_dgzero${sfx} $BB --prior_mode zero --output ck/${tag}_vs_dgzero${sfx}.pt
  run ${tag}_vs_static${sfx} $BB --prior_mode popularity --output ck/${tag}_vs_static${sfx}.pt
  run ${tag}_vs_tvfix${sfx}  $BB --prior_mode trending --trend_strict --tc_counts_full --output ck/${tag}_vs_tvfix${sfx}.pt
}
if [ "$MODE" != text ]; then arms "" ""; fi
if [ "$MODE" = id ]; then echo "[$(date -u +%H:%M)] $tag id DONE"; touch /root/FINAL_DONE; exit 0; fi
while [ ! -f $TXT ]; do sleep 30; done
arms text "--text_emb $TXT"
XT="--text_emb $TXT"; BBT="$XT --backbone ck/${tag}_vs_bbtext.pt --model deltagate-sasrec $PLE"
run ${tag}_vs_bbtextalign     $XT --model sasrec $BBE --output ck/${tag}_vs_bbtext.pt --eval_only --cold_norm_align
run ${tag}_vs_dgzerotextalign $BBT --prior_mode zero --output ck/${tag}_vs_dgzerotext.pt --eval_only --cold_norm_align
run ${tag}_vs_statictextalign $BBT --prior_mode popularity --output ck/${tag}_vs_statictext.pt --eval_only --cold_norm_align
run ${tag}_vs_tvfixtextalign  $BBT --prior_mode trending --trend_strict --tc_counts_full --output ck/${tag}_vs_tvfixtext.pt --eval_only --cold_norm_align
echo "[$(date -u +%H:%M)] $tag DONE"; touch /root/FINAL_DONE
