#!/bin/bash
# 修正版全局时间切分对比（用户 2026-11-19 批准）：
#   backbone / 门控 / embedding / 静态先验只用 <T 训练；时变先验计数用回流前全部交互(--tc_counts_full)。
#   臂: bb, dgzero, static, tvfix(TRIP-TV), fusedfix(TRIP α=0.5)；全部导出逐用户 hit(.npz) 供配对 CI。
# 用法: [WAIT_FOR=/root/DGZ_DONE] [SEED=1] bash run_tcfix.sh <tag:pkl> [...]
# 已有 ck/<tag>_tc_{bb,static,dgzero}.pt (seed1) 时只做 eval_only 导出，不重训。
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEED=${SEED:-1}; R=/root/tcfix; mkdir -p $R ck
if [ -n "${WAIT_FOR:-}" ]; then while [ ! -f "$WAIT_FOR" ]; do sleep 60; done; fi
C="--embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --seed $SEED --time_cut_q 0.7"
BBE="--epochs 25 --patience 5"; PLE="--epochs 15 --patience 4"
sfx=""; [ "$SEED" != 1 ] && sfx="_s$SEED"
ok(){ [ -f "$1" ] && grep -q "FINAL RESULTS" "$1" 2>/dev/null; }
# arm <tag> <pkl> <arm> <model-args>
arm(){ local tag=$1 pkl=$2 a=$3; shift 3
  local ck=ck/${tag}_tc_${a}${sfx}.pt log=$R/${tag}_tc_${a}${sfx}.log npz=$R/${tag}_tc_${a}${sfx}.npz
  [ -f $npz ] && ok $log && return
  if [ -f $ck ]; then
    echo "[$(date -u +%H:%M)] $tag $a eval_only"
    python train.py --data $pkl "$@" $C $PLE --output $ck --eval_only --dump_hits $npz > $log 2>&1
  else
    echo "[$(date -u +%H:%M)] $tag $a train"
    local ep=$PLE; [ "$a" = bb ] && ep=$BBE
    python train.py --data $pkl "$@" $C $ep --output $ck --dump_hits $npz > $log 2>&1
  fi
}
for cfg in "$@"; do
  tag=${cfg%%:*}; pkl=${cfg##*:}
  BB="--backbone ck/${tag}_tc_bb${sfx}.pt --model deltagate-sasrec"
  arm $tag $pkl bb       --model sasrec
  arm $tag $pkl dgzero   $BB --prior_mode zero
  arm $tag $pkl static   $BB --prior_mode popularity
  arm $tag $pkl tvfix    $BB --prior_mode trending --trend_strict --tc_counts_full
  arm $tag $pkl fusedfix $BB --prior_mode trending --trend_strict --tc_counts_full --prior_blend_static 0.5
  echo "[$(date -u +%H:%M)] $tag DONE"
done
touch /root/TCFIX_DONE; echo "TCFIX_DONE $(date -u)"
