#!/bin/bash
# Lightweight ball networks for causal / on-device use: the recipe of ball_h720aug_s0 (run_aug.sh: 30 epochs, dense +
# pseudo + H250, weather / light / camera augmentation, selection on valid3 + h250_valid) with MobileNetV4-Small and
# MobileNetV3-Large encoders at 1280x720 and 896x504, and ResNet-18 at 896x504 as a cheaper reference point; two seeds
# each.  Then exp_mf.py (oracle, offline and causal Viterbi, ball in crop), eval_h250.py and exp_latency.py.
# Needs data/sn/frames720 (sn_build_720.py).  Finished runs (cands.pkl) are skipped.  Log: results/logi/run_light.log
cd "$(dirname "$0")"
PY=.venv/bin/python
L=../results/logi
COMMON="--frames 1 --epochs 30 --extra dense,pseudo,h250 --valid valid3 --valid2 h250_valid --aug"
train() {  # run backbone res seed
  [ -f ../results/eksperymenty/$1/cands.pkl ] && return 0
  echo "$(date +%H:%M) $1 start"
  $PY train_ball_mf.py --run $1 --backbone $2 --res $3 --seed $4 $COMMON > $L/$1.log 2>&1 || { echo "$1 FAILED"; exit 1; }
  echo "$(date +%H:%M) $1 done"
}
for s in 0 1; do
  train ball_h720aug_mnv4s_s$s mobilenetv4s 720 $s
  train ball_h504aug_mnv4s_s$s mobilenetv4s 504 $s
  train ball_h720aug_mnv3l_s$s mobilenetv3l 720 $s
  train ball_h504aug_s$s resnet18 504 $s
done
R="ball_r18 ball_h720aug_s0"
for s in 0 1; do R="$R ball_h720aug_mnv4s_s$s ball_h504aug_mnv4s_s$s ball_h720aug_mnv3l_s$s ball_h504aug_s$s"; done
$PY exp_mf.py $R 2>&1 | grep -v -i warn | tail -32
$PY eval_h250.py $R 2>&1 | grep -v -i warn
$PY exp_latency.py $R 2>&1 | grep -v -i warn
echo "$(date +%H:%M) all done"
