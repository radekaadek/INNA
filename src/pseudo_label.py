"""Pseudo ball labels for the unlabelled challenge clips (sn_build_extra.py) from an offline teacher.

Teacher = average heatmap of the single-frame ball networks (ball_r18, ball_ctrl_s0, ball_ctrl_s1) with horizontal-flip
TTA, sub-pixel peaks, static-logo filter and the offline Viterbi tracker (parameters tuned on valid3).  A sample becomes
a pseudo-positive when the tracker has the ball there with peak score >= tau inside a run of >= L consecutive tracked
samples; (tau, L) are chosen on valid3 as the widest selection with >= PREC precision (2 % of frame width, as
ball_hit_rate).  Everything else is left out of training (no pseudo-negatives: the ball is visible in ~94 % of samples,
so "tracker lost it" mostly means "missed", not "absent").  Pseudo-label quality on test is printed for information.
Output: data/sn/pseudo_challenge.npz (names relative to data/sn, ball boxes) and results/eksperymenty/pseudo/summary.json.
Usage: python pseudo_label.py [--prec 0.95] [--teachers ball_r18,ball_ctrl_s0,ball_ctrl_s1] [--valid valid3] [--split challenge] [--out pseudo_challenge]\nA split stored at every frame (challenge_all) is tracked as 3 interleaved sequences at the 0.12 s step."""
import argparse
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import sn_lib as S
from exp_mf import hit_mask
from exp_topk import oracle, objective
from sn_build import SN
from train_ball_mf import normalise

RES = Path(__file__).resolve().parent.parent / "results"
EXP = RES / "eksperymenty"
OUT = EXP / "pseudo"


def img_path(split, name):
    return SN / name if "/" in name else SN / "frames" / split / name


class Frames(torch.utils.data.Dataset):
    def __init__(self, split, names):
        self.split, self.names = split, names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(Image.open(img_path(self.split, self.names[i])).convert("RGB"))).permute(2, 0, 1)


@torch.no_grad()
def teacher_cands(models, split, names, topk=10, bs=8):
    """Mean sigmoid heatmap over models x {id, hflip}; top-k peaks refined by a 3x3 centroid."""
    out = []
    for x in torch.utils.data.DataLoader(Frames(split, names), batch_size=bs, num_workers=6):
        x = normalise(x.cuda().float() / 255)
        hm = 0
        for m in models:
            hm = hm + m(x).sigmoid() + m(x.flip(3)).sigmoid().flip(3)
        hm = hm / (2 * len(models))
        pk = (hm == F.max_pool2d(hm, 3, 1, 1)).float() * hm
        B, _, h, w = pk.shape
        sc, ix = pk.view(B, -1).topk(topk, dim=1)
        pad = F.pad(hm, (1, 1, 1, 1))[:, 0].cpu().numpy(); sc, ix = sc.cpu().numpy(), ix.cpu().numpy()
        for b in range(B):
            row = []
            for s, j in zip(sc[b], ix[b]):
                yy, xx = divmod(int(j), w); p = pad[b, yy:yy + 3, xx:xx + 3]; t = p.sum() + 1e-9
                dx, dy = (p.sum(0) * [-1, 0, 1]).sum() / t, (p.sum(1) * [-1, 0, 1]).sum() / t
                row.append(((xx + 0.5 + dx) / w, (yy + 0.5 + dy) / h, float(s)))
            out.append(row)
    return out


def runs(est, seq):
    """Length of the run of consecutive tracked samples (same sequence, in index order) each sample belongs to (0 = untracked)."""
    L = np.zeros(len(est), int)
    for s_ in np.unique(seq):
        idx = np.flatnonzero(seq == s_); on = est[idx, 2] > 0; i = 0
        while i < len(idx):
            j = i
            while j < len(idx) and on[j] == on[i]:
                j += 1
            L[idx[i:j]] = (j - i) if on[i] else 0; i = j
    return L


def select(est, seq, tau, minlen):
    return (est[:, 2] >= tau) & (runs(est, seq) >= minlen)


def phase_seq(d):
    """Tracker sequences at the 0.12 s step: a split stored at every frame is tracked as 3 interleaved stride-3 sequences."""
    df = np.diff(d["frame"]); step = int(np.median(df[df > 0])) if len(df) else 3
    return d["seq"] * 3 + (d["frame"] - 1) % 3 if step == 1 else d["seq"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prec", type=float, default=0.95)
    ap.add_argument("--teachers", default="ball_r18,ball_ctrl_s0,ball_ctrl_s1")
    ap.add_argument("--valid", default="valid3")
    ap.add_argument("--split", default="challenge", help="unlabelled split to label (challenge = every 3rd frame, challenge_all = all)")
    ap.add_argument("--out", default="pseudo_challenge", help="output data/sn/<out>.npz; report results/eksperymenty/pseudo/<out>.json")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    models = []
    for t in a.teachers.split(","):
        m = S.BallNet(pretrained=False).cuda().eval(); m.load_state_dict(torch.load((RES / t if (RES / t).exists() else EXP / t) / "best.pt")["state"]); models.append(m)
    V, U = a.valid, a.split
    d = {sp: S.load(sp) for sp in (V, "test", U)}
    seq = {sp: phase_seq(d[sp]) for sp in d}
    c = {}
    for sp in d:
        cache = OUT / f"cands_{a.teachers.replace(',', '+')}_{sp}.pkl"
        if not cache.exists():
            pickle.dump(teacher_cands(models, sp, d[sp]["names"]), open(cache, "wb"))
        c[sp] = S.filter_static(pickle.load(open(cache, "rb")), seq[sp])
    va = d[V]
    grid = itertools.product([0.05, 0.1, 0.2], [0.3, 0.6, 1.0], [0.1, 0.2, 0.3], [4, 8, 16])
    kw = max(((objective(va, S.viterbi(c[V], seq[V], thr=t, lam=l, miss=m, hold=h)), dict(thr=t, lam=l, miss=m, hold=h))
              for t, l, m, h in grid), key=lambda x: x[0])[1]
    est = {sp: S.viterbi(c[sp], seq[sp], **kw) for sp in d}
    rep = {"teachers": a.teachers, "valid": V, "split": U, "viterbi": kw}
    for sp in (V, "test"):
        rep[sp] = {"oracle": oracle(d[sp], c[sp], ks=(1, 10)), "viterbi": S.ball_hit_rate(d[sp], est[sp])}
    # selection on the validation split: max coverage subject to precision >= prec
    hv = hit_mask(va, est[V]); best = None
    for tau, L in itertools.product([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [1, 3, 5, 8, 12]):
        s = select(est[V], seq[V], tau, L)
        if s.sum() and hv[s].mean() >= a.prec and (best is None or s.sum() > best[2]):
            best = (tau, L, int(s.sum()))
    tau, L, _ = best
    rep["selection"] = {"tau": tau, "minlen": L}
    for sp in d:
        s = select(est[sp], seq[sp], tau, L); r = {"n": int(len(s)), "selected": int(s.sum()), "coverage": float(s.mean())}
        if sp != U:
            h = hit_mask(d[sp], est[sp]); vis = d[sp]["ball"][:, 0] >= 0
            r.update(precision=float(h[s].mean()), ball_visible_covered=float(s[vis].mean()))
        rep[sp + "_pseudo"] = r
    s = select(est[U], seq[U], tau, L); e = est[U][s]; r = 0.002
    box = np.stack([e[:, 0] - r, e[:, 1] - r * 1.78, e[:, 0] + r, e[:, 1] + r * 1.78], 1).astype(np.float32)
    ch = d[U]
    np.savez(SN / f"{a.out}.npz", names=ch["names"][s], frame=ch["frame"][s], ball=box, seq=ch["seq"][s], seqs=ch["seqs"],
             score=e[:, 2].astype(np.float32))
    json.dump(rep, open(OUT / ("summary.json" if a.out == "pseudo_challenge" else f"{a.out}.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
