"""Extra ball-training data beyond the stride-4 train split (data/sn/train.npz).

1. train_dense: every train frame already on disk (stride-4 key frames in frames/train plus the neighbour frames of
   sn_build_nb.py in frames_nb/train, i.e. ~3x the samples) with its real SN ball label.  Same 51 clips, no new games.
2. challenge: the 36 unlabelled SN-Tracking-2023 challenge clips (challenge2023.zip from the HF dataset cache),
   every 3rd frame (the make_short sampling step) -> data/sn/frames/challenge/, labels filled in by pseudo_label.py.
Output: data/sn/train_dense.npz and data/sn/challenge.npz with keys names (path relative to data/sn), frame, ball,
seq, seqs.  Usage: python sn_build_extra.py"""
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import sn_build as B
from sn_build import SN, W, H

CHALLENGE_ZIP = next(Path.home().glob(".cache/huggingface/hub/datasets--SoccerNet--SN-Tracking-2023/snapshots/*/challenge2023.zip"))
STRIDE = 3


def save(path, names, frame, ball, seq, seqs):
    np.savez(path, names=np.array(names), frame=np.array(frame), ball=np.array(ball, np.float32).reshape(-1, 4),
             seq=np.array(seq), seqs=np.array(seqs))
    print(path.name, len(names), "samples,", len(seqs), "clips, ball labelled in", f"{100 * (np.array(ball)[:, 0] >= 0).mean():.1f}%", flush=True)


def build_dense():
    tr = np.load(SN / "train.npz"); z = zipfile.ZipFile(SN / "train.zip")
    have = {}
    for sub in ("frames/train", "frames_nb/train"):
        for p in (SN / sub).iterdir():
            have[p.name] = f"{sub}/{p.name}"
    names, frame, ball, seq = [], [], [], []
    for si, clip in enumerate(tr["seqs"]):
        _, lab, _ = B.parse_clip(z, "train", clip)
        for n in sorted(k for k in have if k.startswith(clip + "_")):
            f = int(n[-10:-4])
            names.append(have[n]); frame.append(f); seq.append(si); ball.append(lab.get(f, [-1, -1, -1, -1]))
    save(SN / "train_dense.npz", names, frame, ball, seq, list(tr["seqs"]))


def build_challenge():
    z = zipfile.ZipFile(CHALLENGE_ZIP); allnames = z.namelist()
    clips = sorted({n.split("/")[1] for n in allnames if n.endswith("seqinfo.ini")})
    out = SN / "frames" / "challenge"; out.mkdir(parents=True, exist_ok=True)

    def work(clip):
        zz = zipfile.ZipFile(CHALLENGE_ZIP)
        fr = sorted(int(n[-10:-4]) for n in allnames if n.startswith(f"challenge2023/{clip}/img1/") and n.endswith(".jpg"))
        rows = []
        for f in fr[::STRIDE]:
            name = f"{clip}_{f:06d}.jpg"
            if not (out / name).exists():
                Image.open(io.BytesIO(zz.read(f"challenge2023/{clip}/img1/{f:06d}.jpg"))).convert("RGB").resize((W, H), Image.BILINEAR).save(out / name, quality=90)
            rows.append((f"frames/challenge/{name}", f))
        return rows

    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(work, clips))
    names, frame, seq = [], [], []
    for si, rows in enumerate(res):
        for n, f in rows:
            names.append(n); frame.append(f); seq.append(si)
    save(SN / "challenge.npz", names, frame, -np.ones((len(names), 4)), seq, clips)


if __name__ == "__main__":
    build_dense()
    build_challenge()
