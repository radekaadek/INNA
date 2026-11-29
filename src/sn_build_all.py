"""Every frame (25 fps) of the test clips and of the 6 valid3 clips, for tracking at the full frame rate.

data/sn/test_all.npz, valid3_all.npz (same columns as test.npz; frames/test_all, frames/valid3_all).  The stride-3
samples of test / valid3 are the subset with (frame - 1) % 3 == 0.  Usage: python sn_build_all.py"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import sn_build as B
from sn_build import SN


def build(name, zip_split, clips, zip_path):
    fd = SN / "frames" / name; fd.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda c: B.build_clip(zip_path, zip_split, c, 1, fd), clips))
    cols = {k: [] for k in ("names", "frame", "ball", "boxes", "center", "density", "seq")}
    for si, (clip, rows) in enumerate(res):
        for row in rows:
            for k, v in zip(cols, (*row, si)):
                cols[k].append(v)
    np.savez(SN / f"{name}.npz", names=np.array(cols["names"]), frame=np.array(cols["frame"]), ball=np.stack(cols["ball"]),
             boxes=np.stack(cols["boxes"]), center=np.array(cols["center"], np.float32), density=np.stack(cols["density"]),
             seq=np.array(cols["seq"]), seqs=np.array([c for c, _ in res]))
    print(name, len(cols["names"]), "frames,", len(clips), "clips", flush=True)


if __name__ == "__main__":
    build("valid3_all", "train", list(np.load(SN / "valid3.npz")["seqs"]), SN / "train.zip")
    build("test_all", "test", B.clips_of(SN / "test.zip", "test"), SN / "test.zip")
