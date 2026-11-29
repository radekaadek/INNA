#!/bin/bash
# Overnight: does a 1280x720 input help the ball network (small balls)?  Same recipe as ball_h250full_s0 (30 epochs,
# dense + pseudo + H250, selection on valid3 + h250_valid), two seeds at 720 and a second seed at 504 for a paired
# comparison; then evaluation on H250 test and infactory.  Needs data/sn/frames720 (sn_build_720.py).  About 8 h on an RTX 3060.  Log: results/logi/run_720.log
# Low-priority run (desktop stays usable): NW=3 nice -n 19 ionice -c3 ./run_720.sh
cd "$(dirname "$0")"
PY=.venv/bin/python
L=../results/logi
COMMON="--frames 1 --epochs 30 --extra dense,pseudo,h250 --valid valid3 --valid2 h250_valid"
train() {  # run res seed
  [ -f ../results/eksperymenty/$1/cands.pkl ] && return 0
  echo "$1 start $(date +%H:%M)"
  $PY train_ball_mf.py --run $1 --res $2 --seed $3 $COMMON > $L/$1.log 2>&1 || { echo "$1 FAILED"; exit 1; }
  echo "$1 done $(date +%H:%M)"
}
train ball_h720_s0 720 0
train ball_h250full_s1 504 1
train ball_h720_s1 720 1
$PY exp_mf.py ball_r18 ball_h250full_s0 ball_h250full_s1 ball_h720_s0 ball_h720_s1
$PY eval_h250.py ball_r18 ball_h250full_s0 ball_h250full_s1 ball_h720_s0 ball_h720_s1
# independent test outside SoccerNet: infactory-ai/ball-tracking (Serie A, sn_build_infactory.py)
$PY eval_h250.py --split inf ball_r18 ball_h250full_s0 ball_h250full_s1 ball_h720_s0 ball_h720_s1
$PY eval_inf.py ball_r18 ball_h250full_s0 ball_h250full_s1 ball_h720_s0 ball_h720_s1 | tee ../results/eksperymenty/h250/inf_720.txt
echo "all done $(date +%H:%M)"
