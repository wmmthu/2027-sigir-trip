#!/bin/bash
set -u; cd /root/DeltaGate; R=/root/z; G="0,0.25,0.5,1,2,4,8,16"; WS="7,14,30,60,90,180"
while [ ! -f $R/DONE ]; do sleep 60; done
for tag in "$@"; do
  [ -f $R/${tag}_idpopshort.npz ] && continue; echo "[$(date -u +%H:%M)] $tag idpopshort"
  python train.py --model sasrec --data /root/data/amazon_${tag}_processed.pkl --embed-dim 128 --max-len 50 --batch-size 128 --lr 0.001 --dropout 0.2 --device cuda --num-workers 4 --val_split --seed 1 --time_cut_q 0.7 \
    --epochs 15 --patience 4 --eval_only --output ck/${tag}_vs_bb.pt --pop_grid $G --pop_out $R/${tag}_idpopshort.npz --pop_windows $WS > $R/${tag}_idpopshort.log 2>&1
done; touch $R/DONE2
