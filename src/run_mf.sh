#!/bin/bash
# Multi-frame ball network vs single-frame control, two seeds each (train_ball_mf.py), then exp_mf.py.
# Steps are skipped when results/eksperymenty/<run>/cands.pkl exists.
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY sn_build_nb.py
for spec in "ball_ctrl_s0 1 0" "ball_mf3_s0 3 0" "ball_mf3_s1 3 1" "ball_ctrl_s1 1 1"; do
  set -- $spec
  [ -f ../results/eksperymenty/$1/cands.pkl ] && continue
  $PY train_ball_mf.py --run $1 --frames $2 --seed $3 > ../results/logi/$1.log 2>&1 || exit 1
  echo "$1 done"
done
