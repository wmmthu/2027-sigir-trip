#!/bin/bash
# 补跑 DG-zero（DeltaGate 原版零初始化可学先验）——标准(std) + 全局时间切分(tc)。
# 用法: bash run_dgz.sh <schedule> <tag:pkl> [<tag:pkl> ...]
#   schedule=ep25: backbone 25ep/pat5, plugin 15ep/pat4 （Table 3 口径）
#   schedule=ep60: backbone 60ep/pat12, plugin 30ep/pat8（长 schedule 口径）
# 若 ck/<tag>_<proto>_bb.pt 已存在则直接复用，否则先训 backbone（seed 1，与原表一致）。
# 等待 WAIT_FOR 标记文件(若设置)出现后再开始，避免与卡上现有队列抢 GPU。
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SCHED=$1; shift
if [ "$SCHED" = ep60 ]; then R=/root/fus60; BBE="--epochs 60 --patience 12"; PLE="--epochs 30 --patience 8"
else R=/root/fus; BBE="--epochs 25 --patience 5"; PLE="--epochs 15 --patience 4"; fi
mkdir -p $R ck
if [ -n "${WAIT_FOR:-}" ]; then while [ ! -f "$WAIT_FOR" ]; do sleep 60; done; fi
C="--embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --seed 1"
ok(){ [ -f "$1" ] && grep -q "FINAL RESULTS" "$1" 2>/dev/null; }
for cfg in "$@"; do
  tag=${cfg%%:*}; PKL=${cfg##*:}
  for proto in std tc; do
    tcq=""; [ "$proto" = tc ] && tcq="--time_cut_q 0.7"
    if [ ! -f ck/${tag}_${proto}_bb.pt ]; then
      echo "[$(date -u +%H:%M)] $tag $proto bb"
      python train.py --data $PKL --model sasrec $tcq $BBE $C --output ck/${tag}_${proto}_bb.pt > $R/${tag}_${proto}_bb.log 2>&1
    fi
    log=$R/${tag}_${proto}_dgzero.log
    ok $log && continue
    echo "[$(date -u +%H:%M)] $tag $proto dgzero"
    python train.py --data $PKL --backbone ck/${tag}_${proto}_bb.pt --model deltagate-sasrec $tcq $PLE \
      --prior_mode zero $C --output ck/${tag}_${proto}_dgzero.pt > $log 2>&1
  done
done
touch /root/DGZ_DONE; echo "DGZ_DONE $(date -u)"
