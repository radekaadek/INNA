"""One network for the ball and the players: BallNet (MobileNetV4-Small) with a second stride-4 head for player centres.

Recipe as ball_r18 (10 epochs x 6000 random 512x288 crops of the 896x504 frames, focal loss), on the labelled SN-Tracking
train frames only.  --no-players trains the ball-only control with the identical recipe.  Runs on the CPU if there is no GPU.
The player histogram of a frame is built from the peaks of the player heatmap.  The checkpoint is selected by the ball
top-1 hit on valid3.
Usage: python train_joint.py --run joint_mnv4s_s0 [--no-players] [--seed 0]   -> results/eksperymenty/<run>/{best.pt,train_log.json}"""
import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import sn_lib as S
from sn_build import SN
from train_ball_mf import candidates, normalise

EXP = Path(__file__).resolve().parent.parent / "results" / "eksperymenty"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CW, CH = 512, 288


class JointNet(S.BallNet):
    """BallNet plus a player-centre head on the shared decoder. forward returns (B, 1 or 2, H/4, W/4): ball, players."""

    def __init__(self, players=True, pretrained=True, backbone="mobilenetv4s"):
        super().__init__(pretrained=pretrained, backbone=backbone)
        self.players = None
        if players:
            self.players = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True), nn.Conv2d(64, 1, 1))
            nn.init.constant_(self.players[-1].bias, -4.6)

    def forward(self, x):
        feats = []
        hook = self.out.register_forward_pre_hook(lambda m, i: feats.append(i[0]))  # decoder output, shared by both heads
        ball = super().forward(x)
        hook.remove()
        return ball if self.players is None else torch.cat([ball, self.players(feats[0])], 1)


class BallOnly(nn.Module):
    """View of a JointNet with only the ball channel, for train_ball_mf.candidates."""

    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(x)[:, :1]


class JointCrops(torch.utils.data.Dataset):
    """S.BallCrops sampling (ball inside with probability 0.75), with a second target map for the player centres."""

    def __init__(self, d, n, seed):
        self.d, self.n, self.seed = d, n, seed
        self.pos = np.flatnonzero(d["ball"][:, 0] >= 0); self.neg = np.flatnonzero(d["ball"][:, 0] < 0)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(self.seed * 100_000 + i)
        use_ball = len(self.pos) and (rng.random() < 0.75 or not len(self.neg))
        k = int(rng.choice(self.pos if use_ball else np.arange(len(self.d["names"]))))
        im = np.asarray(Image.open(SN / "frames" / "train" / self.d["names"][k]).convert("RGB"))
        H, W = im.shape[:2]
        b = self.d["ball"][k]
        x0, y0 = rng.randint(0, W - CW), rng.randint(0, H - CH)
        if b[0] >= 0 and use_ball:
            bx, by = (b[0] + b[2]) / 2 * W, (b[1] + b[3]) / 2 * H
            x0 = int(min(max(bx - rng.uniform(16, CW - 16), 0), W - CW)); y0 = int(min(max(by - rng.uniform(16, CH - 16), 0), H - CH))
        x0, y0 = x0 // 4 * 4, y0 // 4 * 4
        hm = torch.zeros(2, CH // 4, CW // 4)
        boxes = self.d["boxes"][k]
        for c, bs in ((0, b[None]), (1, boxes[boxes[:, 0] >= 0])):
            for box in bs:
                if box[0] < 0:
                    continue
                cx, cy = (box[0] + box[2]) / 2 * W - x0, (box[1] + box[3]) / 2 * H - y0
                if 0 <= cx < CW and 0 <= cy < CH:
                    hm[c] = torch.maximum(hm[c], S.gaussian_map(CH // 4, CW // 4, cx / 4, cy / 4))
        x = torch.from_numpy(im[y0:y0 + CH, x0:x0 + CW].copy()).permute(2, 0, 1).float() / 255
        if rng.random() < 0.5:
            x, hm = x.flip(2), hm.flip(2)
        x = (x * rng.uniform(0.75, 1.25) + rng.uniform(-0.1, 0.1)).clamp(0, 1)
        return normalise(x[None])[0], hm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--no-players", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--per-epoch", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    mp.set_start_method("fork", force=True)  # train_ball_mf.candidates passes a lambda to the DataLoader workers
    out = EXP / a.run; out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    tr, va = S.load("train"), S.load("valid3")
    model = JointNet(players=not a.no_players).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * (a.per_epoch // a.bs), pct_start=0.1)
    log, best = [], -1
    for ep in range(a.epochs):
        t0 = time.time(); model.train(); tot, n = np.zeros(2), 0
        ds = JointCrops(tr, a.per_epoch, seed=1000 * a.seed + ep)
        for x, hm in torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=a.workers, drop_last=True):
            y, hm = model(x.to(DEV)), hm.to(DEV)
            losses = [S.focal_loss(y[:, c], hm[:, c]) for c in range(y.shape[1])]
            opt.zero_grad(); sum(losses).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10); opt.step(); sched.step()
            tot[:len(losses)] += [v.item() for v in losses]; n += 1
        c = candidates(BallOnly(model), va, "valid3", 1, dev=DEV)
        hit = S.ball_hit_rate(va, np.array([[*x[0][:2], x[0][2]] for x in c]))["ball_recall"]
        log.append({"epoch": ep + 1, "ball_loss": tot[0] / n, "player_loss": tot[1] / n, "val_top1_hit": hit, "sec": time.time() - t0})
        print(log[-1], flush=True)
        if hit > best:
            best = hit; torch.save({"state": model.state_dict(), "players": not a.no_players}, out / "best.pt")
        json.dump({"args": vars(a), "log": log, "best": best}, open(out / "train_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
