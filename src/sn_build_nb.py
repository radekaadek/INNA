"""Neighbour frames for the multi-frame ball network: for every sample of train / valid3 / test, the frames DT = 3 video
frames (0.12 s, the make_short sampling step) before and after it, resized like the key frames.  Frames already on
disk (valid3 and test are stored every 3rd frame) are reused; missing ones are extracted from the SN zips into
data/sn/frames_nb/<split>/.  Also builds valid3 (the 6 validation clips every 3rd frame, data/sn/valid3.npz) if missing.
Usage: python sn_build_nb.py"""
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

import sn_build as B
from sn_build import SN, W, H

DT = 3
ZIPS = {"train": (SN / "train.zip", "train"), "valid3": (SN / "train.zip", "train"), "test": (SN / "test.zip", "test")}


def build_valid3():
    if (SN / "valid3.npz").exists():
        return
    fd = SN / "frames" / "valid3"; fd.mkdir(parents=True, exist_ok=True)
    clips = B.clips_of(SN / "train.zip", "train")[-B.N_VALID:]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda c: B.build_clip(SN / "train.zip", "train", c, DT, fd), clips))
    cols = {k: [] for k in ("names", "frame", "ball", "boxes", "center", "density", "seq")}
    for si, (clip, rows) in enumerate(res):
        for name, f, bb, pad, c, d in rows:
            for k, v in zip(cols, (name, f, bb, pad, c, d, si)):
                cols[k].append(v)
    np.savez(SN / "valid3.npz", names=np.array(cols["names"]), frame=np.array(cols["frame"]), ball=np.stack(cols["ball"]),
             boxes=np.stack(cols["boxes"]), center=np.array(cols["center"], np.float32), density=np.stack(cols["density"]),
             seq=np.array(cols["seq"]), seqs=np.array([c for c, _ in res]))
    print("valid3", len(cols["names"]), "frames", flush=True)


def nb_path(split, name, delta):
    """Path of the frame `delta` video frames from sample `name` (falls back to the sample itself at clip ends)."""
    clip, f = name[:-11], int(name[-10:-4])
    n = f"{clip}_{f + delta:06d}.jpg"
    for p in (SN / "frames" / split / n, SN / "frames_nb" / split / n):
        if p.exists():
            return p
    return SN / "frames" / split / name


def extract(split):
    zp, zs = ZIPS[split]
    d = np.load(SN / f"{split}.npz"); out = SN / "frames_nb" / split; out.mkdir(parents=True, exist_ok=True)
    todo = {}
    for name in d["names"]:
        clip, f = name[:-11], int(name[-10:-4])
        for g in (f - DT, f + DT):
            n = f"{clip}_{g:06d}.jpg"
            if g >= 1 and not (SN / "frames" / split / n).exists() and not (out / n).exists():
                todo.setdefault(clip, []).append(g)

    def work(clip):
        z = zipfile.ZipFile(zp); names = set(z.namelist()); k = 0
        for g in sorted(set(todo[clip])):
            src = f"{zs}/{clip}/img1/{g:06d}.jpg"
            if src in names:  # past the last frame of the clip: nb_path falls back to the key frame
                Image.open(io.BytesIO(z.read(src))).convert("RGB").resize((W, H), Image.BILINEAR).save(out / f"{clip}_{g:06d}.jpg", quality=90); k += 1
        return k

    with ThreadPoolExecutor(6) as ex:
        n = sum(ex.map(work, list(todo)))
    print(split, "extracted", n, "neighbour frames", flush=True)


if __name__ == "__main__":
    build_valid3()
    for sp in ("train", "valid3", "test"):
        extract(sp)
