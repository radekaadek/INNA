#!/bin/bash
# More ball-training data: dense real train labels and challenge pseudo-labels (single-frame network, same step budget
# as the ball_ctrl_s* control of run_mf.sh), two seeds each, then exp_mf.py.  Finished runs (cands.pkl) are skipped.
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -f ../data/sn/challenge.npz ] || $PY sn_build_extra.py || exit 1
[ -f ../data/sn/pseudo_challenge.npz ] || $PY pseudo_label.py || exit 1
for spec in "ball_pl_s0 pseudo 0" "ball_dense_s0 dense 0" "ball_dpl_s0 dense,pseudo 0" "ball_pl_s1 pseudo 1" "ball_dense_s1 dense 1" "ball_dpl_s1 dense,pseudo 1"; do
  set -- $spec
  [ -f ../results/eksperymenty/$1/cands.pkl ] && continue
  $PY train_ball_mf.py --run $1 --frames 1 --extra $2 --seed $3 > ../results/logi/$1.log 2>&1 || exit 1
  echo "$1 done"
done
$PY exp_mf.py
