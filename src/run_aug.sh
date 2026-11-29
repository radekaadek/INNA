#!/bin/bash
# Weather / light / camera augmentation (augment.py, train_ball_mf.py --aug) on the 720p recipe (as ball_h720_s0/s1:
# 30 epochs, dense + pseudo + H250, selection on valid3 + h250_valid), two seeds; then robustness to synthetic fog /
# light / camera corruptions (eval_robust.py) and the usual clean evaluations (SN test pipeline, H250, infactory).
# About 11 h on the laptop RTX 3060.  Low priority: NW=3 nice -n 19 ionice -c3 ./run_aug.sh   Log: results/logi/run_aug.log
cd "$(dirname "$0")"
PY=.venv/bin/python
L=../results/logi
COMMON="--frames 1 --epochs 30 --extra dense,pseudo,h250 --valid valid3 --valid2 h250_valid --res 720"
train() {  # run seed
  [ -f ../results/eksperymenty/$1/cands.pkl ] && return 0
  echo "$1 start $(date +%H:%M)"
  $PY train_ball_mf.py --run $1 --seed $2 --aug $COMMON > $L/$1.log 2>&1 || { echo "$1 FAILED"; exit 1; }
  echo "$1 done $(date +%H:%M)"
}
$PY eval_robust.py ball_h720_s0 ball_h720_s1 2>&1 | grep -v -i warn | tail -32
train ball_h720aug_s0 0
$PY eval_robust.py ball_h720aug_s0 2>&1 | grep -v -i warn | tail -32
train ball_h720aug_s1 1
$PY eval_robust.py ball_h720aug_s1 2>&1 | grep -v -i warn | tail -32
R="ball_r18 ball_h250full_s0 ball_h720_s0 ball_h720_s1 ball_h720aug_s0 ball_h720aug_s1"
$PY exp_mf.py $R
$PY eval_h250.py $R
$PY eval_h250.py --split inf $R 2>&1 | grep -v -i warn
$PY eval_inf.py $R | tee ../results/eksperymenty/aug/inf.txt
echo "all done $(date +%H:%M)"
