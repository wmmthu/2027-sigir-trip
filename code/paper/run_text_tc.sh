#!/bin/bash
# 阶段 T（仅修正版时间切分，用户 2026-11-19 规定不再跑标准协议）：
#   1) ID+文本 5 臂（已有 ck 则跳过训练）  2) 冷物品范数对齐(--cold_norm_align) 对 5 臂做 eval_only 导出（不重训）
# 用法: bash run_text_tc.sh <tag:pkl:text.npy> [...]
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=/root/text; mkdir -p $R ck
C="--embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --seed 1 --time_cut_q 0.7"
BBE="--epochs 25 --patience 5"; PLE="--epochs 15 --patience 4"
ok(){ [ -f "$1" ] && grep -q "FINAL RESULTS" "$1" 2>/dev/null; }
run(){ local name=$1; shift
  ok $R/$name.log && [ -f $R/$name.npz ] && return
  echo "[$(date -u +%H:%M)] $name"
  python train.py "$@" $C --dump_hits $R/$name.npz > $R/$name.log 2>&1
}
for cfg in "$@"; do
  IFS=: read tag pkl txt <<< "$cfg"
  X="--data $pkl --text_emb $txt"
  BB="$X --backbone ck/${tag}_tc_bbtext.pt --model deltagate-sasrec $PLE"
  declare -A A=(
    [bbtext]="$X --model sasrec $BBE"
    [tvfixtext]="$BB --prior_mode trending --trend_strict --tc_counts_full"
    [statictext]="$BB --prior_mode popularity"
    [dgzerotext]="$BB --prior_mode zero"
    [fusedfixtext]="$BB --prior_mode trending --trend_strict --tc_counts_full --prior_blend_static 0.5"
  )
  for a in bbtext tvfixtext statictext dgzerotext fusedfixtext; do
    run ${tag}_tc_$a ${A[$a]} --output ck/${tag}_tc_$a.pt
  done
  for a in bbtext tvfixtext statictext dgzerotext fusedfixtext; do
    run ${tag}_tc_${a}align ${A[$a]} --output ck/${tag}_tc_$a.pt --eval_only --cold_norm_align
  done
  echo "[$(date -u +%H:%M)] $tag DONE"
done
touch /root/TEXT_DONE; echo "TEXT_DONE $(date -u)"
