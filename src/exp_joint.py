"""One network for ball and players (train_joint.py) against a ball-only control plus a separate player network.

Viterbi settings are tuned on valid3 for each ball network, with the grid of exp_mf.py.  Test metrics: tracked ball recall
(offline and causal), ball in crop and players in crop (ball + players policy, optimised camera path, no look-ahead), and
CPU time of the network forward passes for one frame on 4 threads.
Usage: python exp_joint.py [--joint joint_mnv4s_s0] [--ctrl joint_ctrl_mnv4s_s0]   -> results/eksperymenty/exp_joint.json"""
import argparse
import itertools
import json
import multiprocessing as mp
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import make_short as M
import sm_lib as L
import sn_lib as S
from exp_topk import objective
from sn_build import SN
from train_ball_mf import normalise
from train_joint import DEV, EXP, JointNet

RES = EXP.parent
BINS = 64
PLAYER_NETS = {"mobilenetv4s": "mnv4s_hist", "resnet18": "players_sn_r18"}


def load_joint(run):
    ck = torch.load(EXP / run / "best.pt", map_location="cpu")
    m = JointNet(players=ck["players"], pretrained=False); m.load_state_dict(ck["state"])
    return m.to(DEV).eval()


def load_player_net(run):
    ck = torch.load(RES / run / "best.pt", map_location="cpu"); c = ck["cfg"]
    pm = L.CropNet(c["backbone"], c["head"], c["two_frame"], pretrained=False)
    pm(L.prep(np.zeros((2, 252, 448, 3), np.uint8), None, False, "cpu")); pm.load_state_dict(ck["state"])
    return pm.to(DEV).eval()


def frames(d, split, size=None, bs=8):
    for i in range(0, len(d["names"]), bs):
        ims = [Image.open(SN / "frames" / split / n).convert("RGB") for n in d["names"][i:i + bs]]
        yield np.stack([np.asarray(im.resize(size, Image.BILINEAR) if size else im) for im in ims])


def peaks(hm):
    return (hm == F.max_pool2d(hm, 3, 1, 1)).float() * hm


@torch.no_grad()
def run_joint(model, d, split, thr=0.25, topk=10):
    """Ball candidates per frame and, with a player head, the histogram of player x-positions from the heatmap peaks."""
    cands, hists = [], []
    for ims in frames(d, split):
        y = model(normalise(torch.from_numpy(ims).permute(0, 3, 1, 2).to(DEV).float() / 255)).sigmoid()
        B, C, h, w = y.shape
        sc, ix = peaks(y[:, :1]).view(B, -1).topk(topk, dim=1)
        cands.extend([((int(j) % w + 0.5) / w, (int(j) // w + 0.5) / h, float(s)) for s, j in zip(sc[b], ix[b])] for b in range(B))
        if C == 2:
            p = peaks(y[:, 1:])[:, 0]
            col = torch.where(p >= thr, p, torch.zeros_like(p)).sum(1).cpu().numpy()  # (B, w)
            for row in col:
                hist = np.bincount((np.arange(w) * BINS) // w, weights=row, minlength=BINS)
                hists.append(hist / max(hist.sum(), 1e-9))
    return cands, (np.array(hists) if hists else None)


@torch.no_grad()
def run_player_net(pm, d, split):
    return np.concatenate([pm(L.prep(ims, None, False, DEV)).float().softmax(-1).cpu().numpy() for ims in frames(d, split, (448, 252), 16)])


def crop_metrics(d, est, hists):
    c = np.array([L.clamp_center(v) for v in S.policy_centers(hists, est[:, :2], est[:, 2])])
    c = M.camera_path(c, d["seq"], np.where(est[:, 2] > 0.05, 1.0, M.PATH["wmiss"]), M.PATH["lam1"], M.PATH["lam2"])
    c = np.clip(c, L.FRAC / 2, 1 - L.FRAC / 2)
    vis = d["ball"][:, 0] >= 0; bx = (d["ball"][:, 0] + d["ball"][:, 2]) / 2
    return {"ball_in_crop": float((np.abs(bx[vis] - c[vis]) <= L.FRAC / 2).mean()), "players_in_crop": float(L.coverage(d["boxes"], c).mean())}


def tune(d, cands):
    grid = itertools.product([0.05, 0.1, 0.2], [0.3, 0.6, 1.0], [0.1, 0.2, 0.3], [4, 8, 16])
    return max(((objective(d, S.viterbi(cands, d["seq"], thr=a, lam=b, miss=m, hold=h)), dict(thr=a, lam=b, miss=m, hold=h))
                for a, b, m, h in grid), key=lambda x: x[0])[1]


@torch.no_grad()
def cpu_ms(model, x, reps=50):
    model = model.to("cpu"); model(x)
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); model(x); ts.append(time.perf_counter() - t)
    model.to(DEV)
    return 1000 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="joint_mnv4s_s0")
    ap.add_argument("--ctrl", default="joint_ctrl_mnv4s_s0")
    a = ap.parse_args()
    mp.set_start_method("fork", force=True)
    va, te = S.load("valid3"), S.load("test")
    nets = {"joint": load_joint(a.joint), "ctrl": load_joint(a.ctrl)}
    players = {k: load_player_net(v) for k, v in PLAYER_NETS.items()}
    ball = {}
    for k, m in nets.items():
        kw = tune(va, S.filter_static(run_joint(m, va, "valid3")[0], va["seq"]))
        cands, hists = run_joint(m, te, "test")
        cands = S.filter_static(cands, te["seq"])
        ball[k] = {"params": kw, "off": S.viterbi(cands, te["seq"], **kw), "cau": S.viterbi(cands, te["seq"], lag=0, **kw), "hists": hists}
    ball_x = torch.zeros(1, 3, 504, 896)
    player_x = L.prep(np.zeros((1, 252, 448, 3), np.uint8), None, False, "cpu")
    player_ms, hists = {}, {}
    for k, pm in players.items():
        hists[k] = run_player_net(pm, te, "test")
    torch.set_num_threads(4)
    ms = {k: cpu_ms(m, ball_x) for k, m in nets.items()}
    for k, pm in players.items():
        player_ms[k] = cpu_ms(pm, player_x)
    systems = [("one network (ball + players)", "joint", ball["joint"]["hists"], ms["joint"])]
    systems += [(f"ball control + player {k}", "ctrl", hists[k], ms["ctrl"] + player_ms[k]) for k in players]
    res = {}
    for name, b, h, t in systems:
        r = ball[b]
        res[name] = {"viterbi_params": r["params"], "recall": S.ball_hit_rate(te, r["off"])["ball_recall"],
                     "causal_recall": S.ball_hit_rate(te, r["cau"])["ball_recall"], **crop_metrics(te, r["off"], h), "cpu_ms": t}
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in res[name].items()}, flush=True)
    json.dump(res, open(EXP / "exp_joint.json", "w"), indent=1)


if __name__ == "__main__":
    main()
