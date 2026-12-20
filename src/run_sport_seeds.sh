#!/bin/bash
# Other sports, follow-up (run after run_sport.sh):
#  1. seeds 1 and 2 of every model of Table tab:sports (football, basketball, volleyball and the joint model);
#  2. leave-one-sport-out: ResNet-18 hist trained and selected on two sports, tested on the third (unseen) one,
#     three seeds each.
# Then exp_sport.py (per-run scores and seed means / sds).  Stage-1 recipe of run_sm.sh.  Finished runs are skipped.
# Log: results/logi/run_sport_seeds.log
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
sfx() { [ $1 -eq 0 ] && echo "" || echo "_s$1"; }  # seed 0 runs have no suffix

for s in 1 2; do
  run r18_hist_s$s --sport football --backbone resnet18 --head hist --seed $s
  run mnv4s_hist_s$s --sport football --backbone mobilenetv4s --head hist --seed $s
  for sp in basketball volleyball; do
    run ${sp}_r18_hist_s$s --sport $sp --backbone resnet18 --head hist --seed $s
    run ${sp}_mnv4s_hist_s$s --sport $sp --backbone mobilenetv4s --head hist --seed $s
  done
  run all_r18_hist_s$s --sport all --backbone resnet18 --head hist --seed $s
done

for s in 0 1 2; do
  run loso_nofootball_r18_hist$(sfx $s) --sport basketball,volleyball --backbone resnet18 --head hist --seed $s
  run loso_nobasketball_r18_hist$(sfx $s) --sport football,volleyball --backbone resnet18 --head hist --seed $s
  run loso_novolleyball_r18_hist$(sfx $s) --sport football,basketball --backbone resnet18 --head hist --seed $s
done

$PY exp_sport.py 2>&1 | grep -v -i warn
echo "$(date +%H:%M) all done"
