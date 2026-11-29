#!/bin/bash
# Real ball labels from SoccerNet_v3_H250 added to the round-1 recipe (dense + pseudo), on the valid12 split
# (baseline: ball_r1v12_s*, same data without H250).  Checkpoints selected by mean top-1 of valid12 and h250_valid.
# Phase A: same budget as the baseline (10 x 6000 crops); B: 20 epochs; C: 30 epochs.  Then exp_mf and eval_h250.
cd "$(dirname "$0")"
PY=.venv/bin/python
L=../results/logi
COMMON="--frames 1 --extra dense,pseudo,h250 --train train45 --dense-set train_dense45 --valid valid12 --valid2 h250_valid"
train() {  # run seed epochs
  [ -f ../results/eksperymenty/$1/cands.pkl ] && return
  $PY train_ball_mf.py --run $1 --seed $2 --epochs $3 $COMMON > $L/$1.log 2>&1 || exit 1
  echo "$1 done $(date +%H:%M)"
}
train ball_h250e10_s0 0 10
train ball_h250e10_s1 1 10
train ball_h250e20_s0 0 20
train ball_h250e20_s1 1 20
train ball_h250e30_s0 0 30
$PY exp_mf.py --valid valid12
$PY eval_h250.py --split h250_valid ball_r1v12_s0 ball_r1v12_s1 ball_h250e10_s0 ball_h250e10_s1 ball_h250e20_s0 ball_h250e20_s1 ball_h250e30_s0
