#!/bin/bash
# Other sports (SportsMOT basketball / volleyball): per-sport and joint (all three sports) crop models with the stage-1
# recipe of run_sm.sh, then the cross-sport evaluation (exp_sport.py).  Needs results/sm_{basketball,volleyball}
# (sm_data.py --sport ...).  Finished runs are skipped.  Log: results/logi/run_sport.log
cd "$(dirname "$0")"
PY=.venv/bin/python
R=../results
COMMON="--epochs 20 --patience 8 --max-min 20"
run() {  # run <name> <train_sm args...>
  n=$1; shift
  [ -f $R/$n/done ] && return
  echo "$(date +%H:%M) $n start"
  $PY train_sm.py --run $n "$@" $COMMON > $R/$n.log 2>&1 && touch $R/$n/done || { echo "$n FAILED"; exit 1; }
  echo "$(date +%H:%M) $n done"
}
for sp in basketball volleyball; do
  run ${sp}_r18_hist --sport $sp --backbone resnet18 --head hist
  run ${sp}_mnv4s_hist --sport $sp --backbone mobilenetv4s --head hist
done
run all_r18_hist --sport all --backbone resnet18 --head hist
$PY exp_sport.py 2>&1 | grep -v -i warn
echo "$(date +%H:%M) all done"
