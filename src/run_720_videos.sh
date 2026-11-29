#!/bin/bash
# After run_720.sh: comparison videos, current default (ball_h250full_s0, 896x504) vs the 720p network with the better
# validation score (seed picked on valid3 + h250_valid, not on test).  Output: results/filmy/6_siec_504_i_720/
cd "$(dirname "$0")"
PY=.venv/bin/python
BEST=$($PY -c "
import json
b = lambda r: json.load(open(f'../results/eksperymenty/{r}/train_log.json'))['best']
print(max(['ball_h720_s0', 'ball_h720_s1'], key=b))")
echo "videos: ball_h250full_s0 vs $BEST $(date +%H:%M)"
$PY compare_videos.py ../results/filmy/6_siec_504_i_720 ../data/ext/compare_src/*.mp4 \
  --runs ball_h250full_s0,eksperymenty/$BEST --labels "OBECNA (896x504),NOWA (1280x720, ${BEST#ball_})" 2>&1 | grep -v -i warn
echo "videos done $(date +%H:%M)"
