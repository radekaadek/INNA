"""Robustness of the ball network to weather, light and camera changes: fixed synthetic corruptions (augment.CORRUPTIONS:
fog, dark evening, harsh sun, overcast, stand shadow, rotation, camera tilt, zoom-out) applied to the full frames of SN
test (every 4th sample) and SoccerNet_v3_H250 test, at each network's own resolution.  Geometric corruptions move the
labelled ball with the frame.  Metric: top-1 hit (peak within 2 % of the frame width, score >= 0.05) on frames with a
ball and false alarms (top-1 score >= 0.5) on frames without.  No tracker.
Note: the corruptions come from the same family as the --aug training augmentation (augment.py), so this measures
robustness inside that family; the real-footage checks are H250 / infactory (eval_h250.py) without corruption.
Output: results/eksperymenty/aug/robust.json (+ printed table).  Usage: python eval_robust.py run [run ...]"""
import json
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import augment as A
import sn_lib as S
from eval_h250 import EXP, run_dir
from sn_build import SN
from train_ball_mf import normalise

OUT = EXP / "aug"
SPLITS = {"test": 4, "h250_test": 1}  # split -> subsampling stride


class Corrupted(torch.utils.data.Dataset):
    def __init__(self, d, split, frames_dir, size, corr):
        self.d, self.split, self.dir, self.size, (self.geom, self.photo) = d, split, frames_dir, size, A.CORRUPTIONS[corr]

    def __len__(self):
        return len(self.d["names"])

    def __getitem__(self, i):
        n = self.d["names"][i]
        p = SN / self.dir / ("/".join(n.split("/")[-2:]) if "/" in n else f"{self.split}/{n}")
        im = np.asarray(Image.open(p).convert("RGB")); b = self.d["ball"][i].astype(np.float32)
        assert im.shape[1::-1] == self.size, (p, im.shape)
        H, W = im.shape[:2]
        if self.geom:
            im, b = A.warp(im, b, A.homography(W, H, **self.geom))
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
        if self.photo:
            x = self.photo(x, W, H, random.Random(i))
        return x, torch.from_numpy(b)


@torch.no_grad()
def evaluate(model, d, split, frames_dir, size, corr):
    hits, fa = [], []
    dl = torch.utils.data.DataLoader(Corrupted(d, split, frames_dir, size, corr), batch_size=8, num_workers=3)
    for x, b in dl:
        hm = model(normalise(x.cuda())).sigmoid()
        B, _, h, w = hm.shape
        sc, ix = hm.view(B, -1).max(1)
        px, py = ((ix % w).float() + 0.5) / w, ((ix // w).float() + 0.5) / h
        b = b.cuda(); vis = b[:, 0] >= 0
        gx, gy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        hit = (sc >= 0.05) & (torch.hypot(px - gx, (py - gy) * 0.5625) <= 0.02)
        hits += hit[vis].tolist(); fa += (sc[~vis] >= 0.5).tolist()
    return {"top1": float(np.mean(hits)), "false_alarm": float(np.mean(fa)) if fa else None, "n_ball": len(hits)}


def main():
    runs = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / "robust.json"
    res = json.load(open(p)) if p.exists() else {}
    data = {}
    for s, st in SPLITS.items():
        d = S.load(s); n = len(d["names"]); data[s] = {k: v[::st] if len(v) == n else v for k, v in d.items()}
    for run in runs:
        ck = torch.load(run_dir(run) / "best.pt"); r = ck.get("res", 504)
        fd, size = ("frames720", (1280, 720)) if r == 720 else ("frames", (S.W, S.H))
        m = S.BallNet(pretrained=False).cuda().eval(); m.load_state_dict(ck["state"])
        for split, d in data.items():
            for corr in A.CORRUPTIONS:
                key = f"{run}|{split}|{corr}"
                if key not in res:
                    res[key] = evaluate(m, d, split, fd, size, corr); json.dump(res, open(p, "w"), indent=1, ensure_ascii=False)
                print(f"{run:22s} {split:10s} {corr:22s} top1 {100 * res[key]['top1']:5.1f}", flush=True)
    allruns = sorted({k.split("|")[0] for k in res})
    for split in SPLITS:
        print(f"\n== {split}: top-1 % (false alarms on frames without a ball, clean)\n{'zaburzenie':24s}" + "".join(f"{r[-14:]:>16s}" for r in allruns))
        for corr in A.CORRUPTIONS:
            print(f"{corr:24s}" + "".join(f"{100 * res[k]['top1']:16.1f}" if (k := f"{r}|{split}|{corr}") in res else f"{'-':>16s}" for r in allruns))
        mean = lambda r: np.mean([res[f"{r}|{split}|{c}"]["top1"] for c in A.CORRUPTIONS if c != "czysty" and f"{r}|{split}|{c}" in res])
        print(f"{'średnia z zaburzeń':24s}" + "".join(f"{100 * mean(r):16.1f}" for r in allruns))


if __name__ == "__main__":
    main()
