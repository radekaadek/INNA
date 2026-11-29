"""Single-image ball detection on SoccerNet_v3_H250 (sn_build_h250.py): other games, leagues and broadcasters than SN-Tracking.

Per run: top-1 / top-3 / top-10 hit (peak within 2 % of frame width of the labelled ball centre, score >= 0.05) on images
with a ball, split by main camera / replay frames and by ball width; and the false-alarm rate on images without a ball
(top-1 score >= 0.5).  No tracker (single images).  Candidates cached in results/eksperymenty/h250/cands_<run>_<split>.pkl.
Usage: python eval_h250.py [--split h250_test] [run ...]   (default: ball_r18 ball_dpl_s0 ball_r1v12_s0 ball_r1v12_s1)"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

import sn_lib as S
from train_ball_mf import candidates, set_res

RES = Path(__file__).resolve().parent.parent / "results"
EXP = RES / "eksperymenty"
OUT = EXP / "h250"


def run_dir(run):
    return RES / run if (RES / run / "best.pt").exists() else EXP / run


def cands(run, d, split):
    p = OUT / f"cands_{run}_{split}.pkl"
    if not p.exists():
        ck = torch.load(run_dir(run) / "best.pt"); set_res(ck.get("res", 504))
        m = S.BallNet(pretrained=False).cuda(); m.load_state_dict(ck["state"])
        pickle.dump(candidates(m, d, split, 1), open(p, "wb")); set_res(504)
    return pickle.load(open(p, "rb"))


def metrics(d, c):
    vis = d["ball"][:, 0] >= 0
    gx, gy = (d["ball"][:, 0] + d["ball"][:, 2]) / 2, (d["ball"][:, 1] + d["ball"][:, 3]) / 2
    w = (d["ball"][:, 2] - d["ball"][:, 0]) * 1920

    def hit(k):
        return np.array([any(s >= 0.05 and np.hypot(x - gx[i], (y - gy[i]) * 0.5625) <= 0.02 for x, y, s in c[i][:k]) for i in range(len(c))])

    h1, h3, h10 = hit(1), hit(3), hit(10)
    top = np.array([x[0][2] if x else 0 for x in c])
    r = {"n_ball": int(vis.sum()), "top1": float(h1[vis].mean()), "top3": float(h3[vis].mean()), "top10": float(h10[vis].mean()),
         "false_alarm_no_ball": float((top[~vis] >= 0.5).mean())}
    for name, m in (("main", ~d["replay"]), ("replay", d["replay"])):
        r[f"top1_{name}"] = float(h1[vis & m].mean())
    for lo, hi in ((0, 12), (12, 20), (20, 999)):
        m = vis & (w >= lo) & (w < hi); r[f"top1_w{lo}-{hi}"] = float(h1[m].mean()); r[f"n_w{lo}-{hi}"] = int(m.sum())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--split", default="h250_test")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = S.load(a.split)
    res = {run: metrics(d, cands(run, d, a.split)) for run in (a.runs or ["ball_r18", "ball_dpl_s0", "ball_r1v12_s0", "ball_r1v12_s1"])}
    json.dump(res, open(OUT / f"summary_{a.split}.json", "w"), indent=1)
    cols = ["top1", "top3", "top10", "top1_main", "top1_replay", "top1_w0-12", "top1_w12-20", "top1_w20-999", "false_alarm_no_ball"]
    print(f"{a.split}: {len(d['names'])} images, ball in {next(iter(res.values()))['n_ball']}; ball width bins (px at 1920):",
          {k: v for k, v in next(iter(res.values())).items() if k.startswith("n_w")})
    print(f"{'run':16s}" + "".join(f"{c.replace('top1_', ''):>12s}" for c in cols))
    for run, r in res.items():
        print(f"{run:16s}" + "".join(f"{100 * r[c]:12.1f}" for c in cols))


if __name__ == "__main__":
    main()
