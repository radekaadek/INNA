"""Score MediaPipe AutoFlip's 9:16 crop on the SN-Tracking-2023 test frames.

AutoFlip (MediaPipe v0.8.11, released graph, run on one thread) is run outside this repository on one video per test
clip.  It writes one line per video frame: timestamp, timestamp, x, y, width, height (crop window in source pixels).
Ball in crop and players in crop are computed on the same sampled frames and annotations as for our policies.
Usage: python exp_autoflip.py <folder with SNMOT-*.csv>   -> results/eksperymenty/exp_autoflip.json"""
import json
import sys
from pathlib import Path

import numpy as np

import sm_lib as L
import sn_lib as S

W = 1920
OUT = Path(__file__).resolve().parent.parent / "results" / "eksperymenty"


def main():
    folder = Path(sys.argv[1])
    d = S.load("test")
    left, width = np.zeros(len(d["names"])), np.zeros(len(d["names"]))
    for si, clip in enumerate(d["seqs"]):
        rows = np.loadtxt(folder / f"{clip}.csv", delimiter=",")
        by_frame = {int(round(r[0] / 40000)) + 1: r for r in rows}  # 25 fps, frames count from 1
        for k in np.flatnonzero(d["seq"] == si):
            r = by_frame[int(d["frame"][k])]
            left[k], width[k] = r[2] / W, r[4] / W
    c = left + width / 2
    vis = d["ball"][:, 0] >= 0
    bx = (d["ball"][:, 0] + d["ball"][:, 2]) / 2
    res = {"ball_in_crop": float((np.abs(bx[vis] - c[vis]) <= width[vis] / 2).mean()),
           "players_in_crop": float(L.coverage(d["boxes"], c).mean()),
           "jitter": float(np.mean(np.concatenate([np.abs(np.diff(c[d["seq"] == s])) for s in np.unique(d["seq"])]))),
           "width_min": float(width.min()), "width_max": float(width.max()), "frames": len(c), "ball_visible": int(vis.sum())}
    print(res)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "exp_autoflip.json", "w"), indent=1)


if __name__ == "__main__":
    main()
