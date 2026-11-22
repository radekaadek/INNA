"""Top-K oracle recall and Viterbi (DP) tracker over ball candidates. Tuned on validation only; test reported once for the tuned settings.
Usage: python exp_topk.py   (CPU)  -> results/exp/topk.json"""
import itertools
import json
import pickle
import sys
import numpy as np
import sn_lib as S
from sm_data import ROOT

RES = ROOT / "results"
RUNS = ["ball_r18", "fb_tiny", "fb_r18", "fb_r18_v2"]


def gt_xy(d):
    return (d["ball"][:, 0] + d["ball"][:, 2]) / 2, (d["ball"][:, 1] + d["ball"][:, 3]) / 2


def oracle(d, cands, ks=(1, 2, 3, 5, 10), thr=0.02, min_sc=0.05):
    vis = d["ball"][:, 0] >= 0; gx, gy = gt_xy(d); out = {}
    for k in ks:
        hit = np.array([any(sc >= min_sc and np.hypot(cx - gx[i], (cy - gy[i]) * 0.5625) <= thr for cx, cy, sc in cands[i][:k]) for i in range(len(cands))])
        out[k] = float(hit[vis].mean())
    return out


# the Viterbi tracker lives in sn_lib (also used by make_short.py); re-exported here for the experiment scripts
viterbi = S.viterbi


def objective(d, est):
    c = np.where(est[:, 2] > 0, est[:, 0], 0.5)
    return S.ball_hit_rate(d, est)["ball_recall"] + 0.5 * S.score_sn(d, c, "raw")["ball_in_crop"]


def main():
    va, te = S.load("valid"), S.load("test"); res = {}
    for run in RUNS:
        if run != "ball_r18" and len(sys.argv) > 1 and sys.argv[1] == "r18only":
            continue
        c = pickle.load(open(RES / "exp" / f"cands_{run}.pkl", "rb"))
        vc = S.filter_static(c["valid"], va["seq"]); tc = S.filter_static(c["test"], te["seq"])
        r = {"oracle_valid": oracle(va, vc), "oracle_test_info": oracle(te, tc)}
        # greedy tracker (current), tuned on valid with the same grid as evaluate_sn
        best = max(((objective(va, S.track_ball(vc, va["seq"], thr=t, hold=h)), t, h) for t, h in itertools.product([0.1, 0.2, 0.3, 0.5], [4, 8, 16])))
        g = S.track_ball(vc, va["seq"], thr=best[1], hold=best[2]); gt_ = S.track_ball(tc, te["seq"], thr=best[1], hold=best[2])
        r["greedy"] = {"params": best[1:], "valid": S.ball_hit_rate(va, g), "test": S.ball_hit_rate(te, gt_)}
        # viterbi, tuned on valid
        grid = list(itertools.product([0.05, 0.1, 0.2], [0.3, 0.6, 1.0], [0.1, 0.2, 0.3], [4, 8, 16]))
        sc = [(objective(va, viterbi(vc, va["seq"], thr=a, lam=b, miss=m, hold=h)), a, b, m, h) for a, b, m, h in grid]
        bv = max(sc)
        kw = dict(thr=bv[1], lam=bv[2], miss=bv[3], hold=bv[4])
        r["viterbi"] = {"params": kw, "valid": S.ball_hit_rate(va, viterbi(vc, va["seq"], **kw)), "test": S.ball_hit_rate(te, viterbi(tc, te["seq"], **kw))}
        r["viterbi_lag"] = {str(L): {"valid": S.ball_hit_rate(va, viterbi(vc, va["seq"], lag=L, **kw)), "test": S.ball_hit_rate(te, viterbi(tc, te["seq"], lag=L, **kw))} for L in (0, 2, 4, 8)}
        res[run] = r
        print(run, json.dumps({k: (v if k.startswith("oracle") else {kk: vv for kk, vv in v.items()}) for k, v in r.items()}, default=str), flush=True)
    json.dump(res, open(RES / "exp" / "topk.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
