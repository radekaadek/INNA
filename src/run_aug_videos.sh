#!/bin/bash
# Comparison videos: ball_h720_s0 (no augmentation) vs ball_h720aug_s0 (weather / light / camera augmentation), on the
# clean clips and on clips with synthetic bad conditions (corrupt_video.py).  Output: results/filmy/8_augmentacja/
cd "$(dirname "$0")"
PY=.venv/bin/python
SRC=../data/ext/compare_src; TMP=../data/ext/compare_corrupt; OUT=../results/filmy/8_augmentacja
RUNS=(--runs eksperymenty/ball_h720_s0,eksperymenty/ball_h720aug_s0 --labels "BEZ AUGMENTACJI (h720_s0),Z AUGMENTACJĄ (h720aug_s0)")
mkdir -p $TMP
for c in "ostre słońce:1_ostre_slonce" "cień trybuny:2_cien_trybuny" "ciemno (wieczór):3_ciemno" "mgła b. gęsta (poza tr.):4_mgla_gesta"; do
  name=${c%%:*}; dir=${c##*:}; mkdir -p $TMP/$dir
  for v in SNMOT-116 SNMOT-144 two; do
    f=$TMP/$dir/${v}_${dir#*_}.mp4; [ -f $f ] || $PY corrupt_video.py $SRC/$v.mp4 $f "$name"
  done
  echo "== $name $(date +%H:%M)"
  $PY compare_videos.py $OUT/$dir $TMP/$dir/*.mp4 "${RUNS[@]}" 2>&1 | grep -v -i warn
done
echo "== czyste $(date +%H:%M)"
$PY compare_videos.py $OUT/0_czyste $SRC/*.mp4 "${RUNS[@]}" 2>&1 | grep -v -i warn
echo "videos done $(date +%H:%M)"
