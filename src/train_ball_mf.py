"""Multi-frame ball heatmap network (TrackNet-style motion cue) on SN-Tracking-2023.

Input: the key frame and its neighbours 0.12 s (3 video frames) before and after, stacked as 9 channels in the order
(t, t-1, t+1); --frames 1 is the single-frame control with the identical recipe.  The ResNet-18 conv1 keeps its
ImageNet weights for the key frame and starts at zero for the neighbours, so training starts from the single-frame
network.  Recipe as ball_r18 (train_ball.py): 10 epochs x 6000 random 512x288 crops, AdamW 1e-3 one-cycle, focal loss.
Checkpoints are selected by top-1 hit on --valid (valid3: the 6 validation clips every 3rd frame, sn_build_nb.py; valid12: sn_build_r2.py).
After training, top-10 candidates of the validation split and test are cached in results/eksperymenty/<run>/cands.pkl for exp_mf.py.
--extra dense,pseudo adds more single-frame training data (sn_build_extra.py, pseudo_label.py) at the same step budget.
--res 720 trains and evaluates on 1280x720 frames (data/sn/frames720, sn_build_720.py) with 736x416 crops (same field of
view per crop as 512x288 at 896x504); the resolution is stored in best.pt ("res").
--aug adds weather / light / camera augmentation (augment.py).
Usage: python train_ball_mf.py --run ball_mf3 --frames 3 [--seed 0] [--extra dense,pseudo] [--res 720] [--aug]"""
import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import augment as A
import sm_lib as L
import sn_lib as S
from sn_build import SN, W, H
from sn_build_nb import DT, nb_path

RES = Path(__file__).resolve().parent.parent / "results"
EXP = RES / "eksperymenty"  # experiment runs (results/README.md)
NW = int(os.environ.get("NW", 6))  # DataLoader workers (NW=3 leaves CPU for desktop use)
FRAMES = "frames"  # frame folder under data/sn: "frames" (896x504) or "frames720" (1280x720, set_res(720))
CROP = {504: (512, 288), 720: (736, 416)}


def set_res(res):
    global FRAMES
    FRAMES = "frames720" if res == 720 else "frames"


def load_stack(split, name, frames):
    """(H, W, 3*frames) uint8: key frame, then t-DT, t+DT.  A name containing "/" is a path relative to data/sn (--extra)."""
    if FRAMES == "frames":
        p = SN / name if "/" in name else SN / "frames" / split / name
    else:  # frames720/<split dir>/<file>, also for names under frames_nb/
        p = SN / FRAMES / ("/".join(name.split("/")[-2:]) if "/" in name else f"{split}/{name}")
    ims = [np.asarray(Image.open(p).convert("RGB"))]
    if frames == 3:
        assert FRAMES == "frames", "3-frame input only at 896x504"
        ims += [np.asarray(Image.open(nb_path(split, name, d)).convert("RGB")) for d in (-DT, DT)]
    return np.concatenate(ims, 2)


class BallCropsMF(S.BallCrops):
    """S.BallCrops with stacked neighbour frames (same crop / flip / jitter for all) and random swap of t-1 / t+1."""

    def __init__(self, d, split, n, frames, aug=False, **kw):
        super().__init__(d, split, n, **kw); self.frames, self.aug = frames, aug

    def __getitem__(self, i):
        rng = random.Random(self.rng.random() + i)
        use_ball = len(self.pos) and (rng.random() < self.p_pos or not len(self.neg))
        k = int(rng.choice(self.pos if use_ball else np.arange(len(self.d["names"]))))
        im = load_stack(self.split, self.d["names"][k], self.frames)
        b = self.d["ball"][k]
        if self.aug and rng.random() < A.P["geom"]:  # other camera angle / zoom (augment.py)
            im, b = A.geom(im, b, rng)
        H, W = im.shape[:2]
        x0, y0 = rng.randint(0, W - self.cw), rng.randint(0, H - self.ch)
        if b[0] >= 0 and use_ball:
            bx, by = (b[0] + b[2]) / 2 * W, (b[1] + b[3]) / 2 * H
            x0 = int(min(max(bx - rng.uniform(16, self.cw - 16), 0), W - self.cw)); y0 = int(min(max(by - rng.uniform(16, self.ch - 16), 0), H - self.ch))
        x0, y0 = x0 // 4 * 4, y0 // 4 * 4
        crop = im[y0:y0 + self.ch, x0:x0 + self.cw]
        hm = torch.zeros(self.ch // 4, self.cw // 4)
        if b[0] >= 0:
            bx, by = (b[0] + b[2]) / 2 * W - x0, (b[1] + b[3]) / 2 * H - y0
            if 0 <= bx < self.cw and 0 <= by < self.ch:
                hm = S.gaussian_map(self.ch // 4, self.cw // 4, bx / 4, by / 4)
        x = torch.from_numpy(crop.copy()).permute(2, 0, 1).float() / 255
        if self.aug:  # fog, exposure / colour, sun and shadow, noise (augment.py)
            x = A.photo(x, x0, y0, W, H, rng)
        if rng.random() < 0.5:
            x, hm = x.flip(2), hm.flip(1)
        if self.frames == 3 and rng.random() < 0.5:  # time reversal
            x = x[[0, 1, 2, 6, 7, 8, 3, 4, 5]]
        if not self.aug:
            x = (x * rng.uniform(0.75, 1.25) + rng.uniform(-0.1, 0.1)).clamp(0, 1)
        return normalise(x[None])[0], hm[None]


def normalise(x):
    """(B, 3*frames, H, W) in [0, 1] -> ImageNet-normalised, per RGB triple."""
    B, C, h, w = x.shape
    return ((x.view(B, C // 3, 3, h, w) - L.MEAN.to(x.device)[:, None]) / L.STD.to(x.device)[:, None]).view(B, C, h, w)


@torch.no_grad()
def candidates(model, d, split, frames, dev="cuda", bs=8, topk=10):
    """Full-frame inference -> per sample up to `topk` (cx, cy, score), normalised coordinates."""
    model.eval(); out = []
    ds = [(split, n, frames) for n in d["names"]]
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=NW, collate_fn=lambda b: torch.stack(
        [torch.from_numpy(load_stack(*t)).permute(2, 0, 1) for t in b]))
    for x in dl:
        hm = model(normalise(x.to(dev).float() / 255)).sigmoid()
        pk = (hm == F.max_pool2d(hm, 3, 1, 1)).float() * hm
        B, _, h, w = pk.shape
        sc, ix = pk.view(B, -1).topk(topk, dim=1)
        out.extend([((int(j) % w + 0.5) / w, (int(j) // w + 0.5) / h, float(s)) for s, j in zip(sc[b], ix[b])] for b in range(B))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--frames", type=int, choices=[1, 3], default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--per-epoch", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--extra", default="", help="comma list: dense (all train frames on disk, real labels), pseudo (challenge pseudo-labels), h250 (SoccerNet_v3_H250 train images, sn_build_h250.py)")
    ap.add_argument("--train", default="train", help="labelled train split (stride-4 frames in frames/train), e.g. train45")
    ap.add_argument("--dense-set", default="train_dense"); ap.add_argument("--pseudo-set", default="pseudo_challenge")
    ap.add_argument("--valid", default="valid3", help="checkpoint selection split, e.g. valid12")
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", *S.TIMM_BALL_BACKBONES],
                    help="encoder of BallNet: resnet18 or a lightweight network (single-frame input only)")
    ap.add_argument("--res", type=int, default=504, choices=[504, 720], help="frame height: 504 (896x504) or 720 (1280x720, frames720)")
    ap.add_argument("--aug", action="store_true", help="weather / light / camera augmentation (augment.py): fog, exposure, "
                    "colour, sun and shadow, noise, rotation / zoom / keystone tilt")
    ap.add_argument("--valid2", default="", help="second selection split (e.g. h250_valid): checkpoints selected by the mean top-1 of both")
    a = ap.parse_args()
    out = EXP / a.run; out.mkdir(parents=True, exist_ok=True); set_res(a.res); cw, ch = CROP[a.res]
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed); torch.backends.cudnn.benchmark = True
    tr, va, te = S.load(a.train), S.load(a.valid), S.load("test")
    va2 = S.load(a.valid2) if a.valid2 else None
    extra = [e for e in a.extra.split(",") if e]
    if extra:
        assert a.frames == 1, "--extra only for the single-frame network"
        parts = [S.load(a.dense_set)] if "dense" in extra else [{"names": np.array([f"frames/train/{n}" for n in tr["names"]]), "ball": tr["ball"]}]
        if "pseudo" in extra:
            parts.append(S.load(a.pseudo_set))
        if "h250" in extra:
            parts.append(S.load("h250_train"))
        tr = {"names": np.concatenate([p["names"] for p in parts]), "ball": np.concatenate([p["ball"] for p in parts])}
        print("training samples:", [len(p["names"]) for p in parts], flush=True)
    model = S.BallNet(in_ch=3 * a.frames, backbone=a.backbone).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * (a.per_epoch // a.bs), pct_start=0.1)
    log, best = [], -1
    for ep in range(a.epochs):
        t0 = time.time(); model.train(); tot, n = 0.0, 0
        ds = BallCropsMF(tr, "train", a.per_epoch, a.frames, aug=a.aug, seed=1000 * a.seed + ep, cw=cw, ch=ch)
        for x, hm in torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=NW, drop_last=True):
            loss = S.focal_loss(model(x.cuda(non_blocking=True)), hm.cuda(non_blocking=True))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10); opt.step(); sched.step()
            tot += loss.item(); n += 1
        hits = []
        for dv, nm in ((va, a.valid), (va2, a.valid2)) if a.valid2 else ((va, a.valid),):
            c = candidates(model, dv, nm, a.frames)
            hits.append(S.ball_hit_rate(dv, np.array([[*x[0][:2], x[0][2]] if x else [0, 0, 0] for x in c]))["ball_recall"])
        hit = float(np.mean(hits))
        log.append({"epoch": ep + 1, "train_loss": tot / n, "val_top1_hit": hits[0], **({"val2_top1_hit": hits[1]} if a.valid2 else {}),
                    "sec": time.time() - t0}); print(log[-1], flush=True)
        if hit > best:
            best = hit; torch.save({"state": model.state_dict(), "frames": a.frames, "res": a.res, "backbone": a.backbone}, out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt")["state"])
    pickle.dump({a.valid: candidates(model, va, a.valid, a.frames), "test": candidates(model, te, "test", a.frames)}, open(out / "cands.pkl", "wb"))
    json.dump({"args": vars(a), "log": log, "best": best}, open(out / "train_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
