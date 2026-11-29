#!/bin/bash
# Pseudo-label round 2 with the larger validation set (valid12; train45 = train without the 6 moved clips).
# r1v12: round-1 recipe (dense real labels + round-1 pseudo-labels) retrained on the new split = baseline and teacher.
# r2v12: same, with pseudo-labels on every challenge frame from the r1v12 teacher ensemble.  Two seeds each, then exp_mf.
cd "$(dirname "$0")"
PY=.venv/bin/python
L=../results/logi
[ -f ../data/sn/challenge_all.npz ] || $PY sn_build_r2.py || exit 1
COMMON="--frames 1 --extra dense,pseudo --train train45 --dense-set train_dense45 --valid valid12"
train() {  # run seed pseudo-set
  [ -f ../results/eksperymenty/$1/cands.pkl ] && return
  $PY train_ball_mf.py --run $1 --seed $2 --pseudo-set $3 $COMMON > $L/$1.log 2>&1 || exit 1
  echo "$1 done"
}
train ball_r1v12_s0 0 pseudo_challenge
train ball_r1v12_s1 1 pseudo_challenge
[ -f ../data/sn/pseudo_r2.npz ] || $PY pseudo_label.py --teachers ball_r1v12_s0,ball_r1v12_s1 --valid valid12 --split challenge_all --out pseudo_r2 > $L/pseudo_r2.log 2>&1 || exit 1
echo "pseudo_r2 done"
train ball_r2v12_s0 0 pseudo_r2
train ball_r2v12_s1 1 pseudo_r2
$PY exp_mf.py --valid valid12
