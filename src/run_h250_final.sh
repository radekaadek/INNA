#!/bin/bash
# Final H250 model on the full SN train split (51 clips; selection on valid3 + h250_valid), epochs chosen from the
# run_h250.sh study: 30 if ball_h250e30_s0 beats ball_h250e20_s0 on the mean selection score by > 0.5 pts, else 20.
cd "$(dirname "$0")"
PY=.venv/bin/python
L=../results/logi
until grep -q "^run " $L/run_h250.log 2>/dev/null && grep -q "h250_valid" $L/run_h250.log; do sleep 60; done
EP=$($PY -c "
import json
b = lambda r: json.load(open(f'../results/eksperymenty/{r}/train_log.json'))['best']
print(30 if b('ball_h250e30_s0') > b('ball_h250e20_s0') + 0.005 else 20)")
echo "final epochs: $EP"
[ -f ../results/eksperymenty/ball_h250full_s0/cands.pkl ] || $PY train_ball_mf.py --run ball_h250full_s0 --seed 0 --epochs $EP --frames 1 \
  --extra dense,pseudo,h250 --valid valid3 --valid2 h250_valid > $L/ball_h250full_s0.log 2>&1 || exit 1
echo "ball_h250full_s0 done $(date +%H:%M)"
$PY exp_mf.py ball_r18 ball_dpl_s0 ball_dpl_s1 ball_h250full_s0
$PY eval_h250.py ball_r18 ball_dpl_s0 ball_dpl_s1 ball_r1v12_s0 ball_r1v12_s1 ball_h250e10_s0 ball_h250e10_s1 ball_h250e20_s0 ball_h250e20_s1 ball_h250e30_s0 ball_h250full_s0
