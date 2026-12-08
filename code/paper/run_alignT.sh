#!/bin/bash
# 阶段 F 追加：训练时对齐(插件训练即开 --cold_norm_align)。等 run_final.sh 文本链完成(FINAL_DONE)后运行，完成 touch /root/ALIGNT_DONE。
# 用法: bash run_alignT.sh <tag>
set -u; cd /root/DeltaGate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
tag=$1; PKL=/root/data/amazon_${tag}_processed.pkl; TXT=/root/data/text_${tag}.npy; R=/root/final
while [ ! -f /root/FINAL_DONE ]; do sleep 60; done
C="--data $PKL --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --seed 1 --time_cut_q 0.7 --val_split"
BBT="--text_emb $TXT --backbone ck/${tag}_vs_bbtext.pt --model deltagate-sasrec --epochs 15 --patience 4 --cold_norm_align"
ok(){ [ -f "$1" ] && grep -q "FINAL RESULTS" "$1" 2>/dev/null; }
run(){ local name=$1; shift
  ok $R/$name.log && [ -f $R/$name.npz ] && return
  echo "[$(date -u +%H:%M)] $name"
  python train.py "$@" $C --dump_hits $R/$name.npz > $R/$name.log 2>&1
}
run ${tag}_vs_dgzerotextalignT $BBT --prior_mode zero --output ck/${tag}_vs_dgzerotextalignT.pt
run ${tag}_vs_statictextalignT $BBT --prior_mode popularity --output ck/${tag}_vs_statictextalignT.pt
run ${tag}_vs_tvfixtextalignT  $BBT --prior_mode trending --trend_strict --tc_counts_full --output ck/${tag}_vs_tvfixtextalignT.pt
echo "[$(date -u +%H:%M)] $tag alignT DONE"; touch /root/ALIGNT_DONE
