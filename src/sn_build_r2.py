"""Data for pseudo-label round 2 with a larger validation set.

valid12: the 6 old validation clips plus the last 6 train clips, every 3rd frame (data/sn/valid12.npz,
frames/valid12).  train45 / train_dense45: train.npz / train_dense.npz without those 6 clips.  challenge_all: every
frame of the 36 unlabelled challenge clips (27k; frames/challenge).  Usage: python sn_build_r2.py"""
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

import sn_build as B
from sn_build import SN, W, H
from sn_build_extra import CHALLENGE_ZIP, save

N_MOVE = 6


def moved():
    return list(np.load(SN / "train.npz")["seqs"][-N_MOVE:])


def build_valid12():
    fd = SN / "frames" / "valid12"; fd.mkdir(parents=True, exist_ok=True)
    clips = moved() + B.clips_of(SN / "train.zip", "train")[-B.N_VALID:]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda c: B.build_clip(SN / "train.zip", "train", c, 3, fd), clips))
    cols = {k: [] for k in ("names", "frame", "ball", "boxes", "center", "density", "seq")}
    for si, (clip, rows) in enumerate(res):
        for name, f, bb, pad, c, d in rows:
            for k, v in zip(cols, (name, f, bb, pad, c, d, si)):
                cols[k].append(v)
    np.savez(SN / "valid12.npz", names=np.array(cols["names"]), frame=np.array(cols["frame"]), ball=np.stack(cols["ball"]),
             boxes=np.stack(cols["boxes"]), center=np.array(cols["center"], np.float32), density=np.stack(cols["density"]),
             seq=np.array(cols["seq"]), seqs=np.array([c for c, _ in res]))
    print("valid12", len(cols["names"]), "samples,", len(clips), "clips", flush=True)


def drop_moved(src, dst):
    d = dict(np.load(SN / f"{src}.npz")); mv = moved()
    keep = ~np.isin(d["seqs"][d["seq"]], mv)
    out = {k: (v[keep] if len(v) == len(keep) else v) for k, v in d.items()}
    np.savez(SN / f"{dst}.npz", **out)
    print(dst, int(keep.sum()), "samples", flush=True)


def build_challenge_all():
    z = zipfile.ZipFile(CHALLENGE_ZIP); allnames = z.namelist()
    clips = sorted({n.split("/")[1] for n in allnames if n.endswith("seqinfo.ini")})
    out = SN / "frames" / "challenge"

    def work(clip):
        zz = zipfile.ZipFile(CHALLENGE_ZIP); rows = []
        for f in sorted(int(n[-10:-4]) for n in allnames if n.startswith(f"challenge2023/{clip}/img1/") and n.endswith(".jpg")):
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
    save(SN / "challenge_all.npz", names, frame, -np.ones((len(names), 4)), seq, clips)


if __name__ == "__main__":
    build_valid12()
    drop_moved("train", "train45")
    drop_moved("train_dense", "train_dense45")
    build_challenge_all()
