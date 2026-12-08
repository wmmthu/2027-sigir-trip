#!/bin/bash
# 阶段 T（PREREG）：ID+文本混合 item 表示。时间切分(修正版) 5 臂 + 标准协议 2 臂，全部导出逐用户 hit。
# 用法: bash run_text.sh <tag:pkl:text.npy> [...]
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=/root/text; mkdir -p $R ck
C="--embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --seed 1"
BBE="--epochs 25 --patience 5"; PLE="--epochs 15 --patience 4"
ok(){ [ -f "$1" ] && grep -q "FINAL RESULTS" "$1" 2>/dev/null; }
run(){ local name=$1; shift
  ok $R/$name.log && [ -f $R/$name.npz ] && return
  echo "[$(date -u +%H:%M)] $name"
  python train.py "$@" $C --output ck/$name.pt --dump_hits $R/$name.npz > $R/$name.log 2>&1
}
for cfg in "$@"; do
  IFS=: read tag pkl txt <<< "$cfg"
  X="--data $pkl --text_emb $txt"
  # 时间切分(修正版)
  TC="--time_cut_q 0.7"
  run ${tag}_tc_bbtext       $X $TC --model sasrec $BBE
  BB="$X $TC --backbone ck/${tag}_tc_bbtext.pt --model deltagate-sasrec $PLE"
  run ${tag}_tc_tvfixtext    $BB --prior_mode trending --trend_strict --tc_counts_full
  run ${tag}_tc_statictext   $BB --prior_mode popularity
  run ${tag}_tc_dgzerotext   $BB --prior_mode zero
  run ${tag}_tc_fusedfixtext $BB --prior_mode trending --trend_strict --tc_counts_full --prior_blend_static 0.5
  # 标准协议对照
  run ${tag}_std_bbtext      $X --model sasrec $BBE
  run ${tag}_std_tvtext      $X --backbone ck/${tag}_std_bbtext.pt --model deltagate-sasrec $PLE --prior_mode trending --trend_strict
  echo "[$(date -u +%H:%M)] $tag DONE"
done
touch /root/TEXT_DONE; echo "TEXT_DONE $(date -u)"
