"""Evaluate the multi-frame ball networks (train_ball_mf.py) against the single-frame control and ball_r18.

Per run: oracle top-1/3/10 recall, Viterbi (grid of exp_topk tuned on valid3 per run) offline and causal recall /
precision, hit rate for small (< 8 px wide at 1080p) and fast (> 30 px per sample at 1080p) balls, and ball-in-crop of
the full make_short pipeline (Viterbi -> ball+player policy -> optimised camera path).  Test numbers use the settings
tuned on valid3 only.  Output: results/eksperymenty/exp_mf/summary.json and a table on stdout.
Usage: python exp_mf.py [--valid valid12] [run ...]   (default: ball_r18 and every results/eksperymenty/ball_*_s*/cands.pkl)"""
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import make_short as M
import sm_lib as L
import sn_lib as S
from exp_topk import oracle, objective
from sn_build import SN
from train_ball_mf import candidates

RES = Path(__file__).resolve().parent.parent / "results"
EXP = RES / "eksperymenty"
OUT = EXP / "exp_mf"
VALID = "valid3"  # set by --valid
SPLITS = (VALID, "test")


def cands_of(run, d):
    if run == "ball_r18":  # original single-frame network, same inference code (frames=1)
        p = OUT / f"cands_ball_r18_{VALID}.pkl"
        if not p.exists():
            m = S.BallNet(pretrained=False).cuda(); m.load_state_dict(torch.load(RES / run / "best.pt")["state"])
            pickle.dump({sp: candidates(m, d[sp], sp, 1) for sp in SPLITS}, open(p, "wb"))
        return pickle.load(open(p, "rb"))
    return pickle.load(open(EXP / run / "cands.pkl", "rb"))


@torch.no_grad()
def player_hists(d, split):
    p = OUT / f"hists_{split}.npy"
    if not p.exists():
        ck = torch.load(RES / "players_sn_r18" / "best.pt", map_location="cpu"); c = ck["cfg"]
        pm = L.CropNet(c["backbone"], c["head"], c["two_frame"], pretrained=False)
        pm(L.prep(np.zeros((2, 252, 448, 3), np.uint8), None, False, "cpu")); pm.load_state_dict(ck["state"]); pm = pm.cuda().eval()
        out = []
        for i in range(0, len(d["names"]), 16):
            ims = np.stack([np.asarray(Image.open(SN / "frames" / split / n).convert("RGB").resize((448, 252), Image.BILINEAR)) for n in d["names"][i:i + 16]])
            out.append(pm(L.prep(ims, None, False, "cuda")).float().softmax(-1).cpu().numpy())
        np.save(p, np.concatenate(out))
    return np.load(p)


def bins(d):
    """Masks of ball-visible samples: small ball (< 8 px wide at 1920) and fast ball (> 30 px since the previous sample)."""
    vis = d["ball"][:, 0] >= 0
    w = (d["ball"][:, 2] - d["ball"][:, 0]) * 1920
    cx, cy = (d["ball"][:, 0] + d["ball"][:, 2]) / 2 * 1920, (d["ball"][:, 1] + d["ball"][:, 3]) / 2 * 1080
    sp = np.full(len(vis), np.nan)
    same = (d["seq"][1:] == d["seq"][:-1]) & vis[1:] & vis[:-1]
    sp[1:][same] = np.hypot(np.diff(cx), np.diff(cy))[same]
    return {"small": vis & (w < 8), "fast": vis & (sp > 30)}


def hit_mask(d, est, thr=0.02):
    gx, gy = (d["ball"][:, 0] + d["ball"][:, 2]) / 2, (d["ball"][:, 1] + d["ball"][:, 3]) / 2
    return (est[:, 2] > 0) & (np.hypot(est[:, 0] - gx, (est[:, 1] - gy) * 0.5625) <= thr)


def ball_in_crop(d, est, hists):
    c = np.array([L.clamp_center(v) for v in S.policy_centers(hists, est[:, :2], est[:, 2])])
    c = M.camera_path(c, d["seq"], np.where(est[:, 2] > 0.05, 1.0, M.PATH["wmiss"]), M.PATH["lam1"], M.PATH["lam2"])
    c = np.clip(c, L.FRAC / 2, 1 - L.FRAC / 2)
    vis = d["ball"][:, 0] >= 0; bx = (d["ball"][:, 0] + d["ball"][:, 2]) / 2
    return float((np.abs(bx[vis] - c[vis]) <= L.FRAC / 2).mean())


def evaluate(run, d, hists):
    c = cands_of(run, d)
    c = {sp: S.filter_static(c[sp], d[sp]["seq"]) for sp in SPLITS}
    va = d[VALID]
    grid = itertools.product([0.05, 0.1, 0.2], [0.3, 0.6, 1.0], [0.1, 0.2, 0.3], [4, 8, 16])
    kw = max(((objective(va, S.viterbi(c[VALID], va["seq"], thr=a, lam=b, miss=m, hold=h)), dict(thr=a, lam=b, miss=m, hold=h))
              for a, b, m, h in grid), key=lambda x: x[0])[1]
    r = {"viterbi_params": kw}
    for sp in SPLITS:
        dd = d[sp]; vis = dd["ball"][:, 0] >= 0
        top1 = np.array([[*x[0][:2], x[0][2]] if x else [0, 0, 0] for x in c[sp]])
        off = S.viterbi(c[sp], dd["seq"], **kw); cau = S.viterbi(c[sp], dd["seq"], lag=0, **kw)
        h = hit_mask(dd, off); bm = bins(dd)
        r[sp] = {"oracle": oracle(dd, c[sp], ks=(1, 3, 10)), "raw_top1": S.ball_hit_rate(dd, top1)["ball_recall"],
                 "viterbi": S.ball_hit_rate(dd, off), "causal": S.ball_hit_rate(dd, cau),
                 "small_hit": float(h[bm["small"]].mean()), "fast_hit": float(h[bm["fast"]].mean()),
                 "n_small": int(bm["small"].sum()), "n_fast": int(bm["fast"].sum()),
                 "ball_in_crop": ball_in_crop(dd, off, hists[sp])}
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    global VALID, SPLITS
    args = sys.argv[1:]
    if args[:1] == ["--valid"]:
        VALID, args = args[1], args[2:]; SPLITS = (VALID, "test")
    runs = args or ["ball_r18"] + sorted(p.parent.name for p in EXP.glob("ball_*_s*/cands.pkl")
                                         if VALID in pickle.load(open(p, "rb")))
    d = {sp: S.load(sp) for sp in SPLITS}
    hists = {sp: player_hists(d[sp], sp) for sp in SPLITS}
    res = {run: evaluate(run, d, hists) for run in runs}
    sp = OUT / ("summary.json" if VALID == "valid3" else f"summary_{VALID}.json")
    old = json.load(open(sp)) if sp.exists() else {}
    json.dump({**old, **res}, open(sp, "w"), indent=1)  # merge: evaluating a few runs keeps the others
    cols = [("oracle top1", lambda t: t["oracle"][1]), ("oracle top10", lambda t: t["oracle"][10]), ("Viterbi R", lambda t: t["viterbi"]["ball_recall"]),
            ("Viterbi P", lambda t: t["viterbi"]["ball_precision"]), ("causal R", lambda t: t["causal"]["ball_recall"]),
            ("small", lambda t: t["small_hit"]), ("fast", lambda t: t["fast_hit"]), ("ball in crop", lambda t: t["ball_in_crop"])]
    for sp in SPLITS:
        print(f"\n== {sp}\n{'run':16s}" + "".join(f"{n:>14s}" for n, _ in cols))
        for run, r in res.items():
            print(f"{run:16s}" + "".join(f"{100 * f(r[sp]):14.1f}" for _, f in cols))
    print(f"\nViterbi params (tuned on {VALID}):", {run: r["viterbi_params"] for run, r in res.items()})


if __name__ == "__main__":
    main()
