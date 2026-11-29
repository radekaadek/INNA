"""Training / evaluation frames at 1280x720 (instead of 896x504) for a higher-resolution ball network.

Mirrors data/sn/frames/<split>/<name> into data/sn/frames720/<split>/<name> for the splits used by the H250 recipe
(train_dense, pseudo_challenge, h250_train/valid/test, valid3, test); the npz files are shared (names and normalised
labels do not depend on the resolution).  Sources: SN-Tracking zips (train, test, challenge2023) and the H250 originals.
Usage: python sn_build_720.py [split ...]"""
import io
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from sn_build import SN, ROOT
from sn_build_extra import CHALLENGE_ZIP

W7, H7 = 1280, 720
SPLITS = ["valid3", "test", "h250_valid", "h250_test", "h250_train", "pseudo_challenge", "train_dense"]
ZIPS = {"train": SN / "train.zip", "test": SN / "test.zip", "challenge2023": CHALLENGE_ZIP}
H250 = ROOT / "data" / "ext" / "h250" / "YOLO"
_tl = threading.local()


def clip_index():
    idx = {}
    for prefix, p in ZIPS.items():
        for n in zipfile.ZipFile(p).namelist():
            q = n.split("/")
            if len(q) == 4 and q[2] == "img1" and q[0] == prefix:
                idx.setdefault(q[1], prefix)
    return idx


def source(rel, idx):
    """rel = '<split dir>/<file>' under frames/ -> PIL image at the original resolution."""
    sdir, name = rel.split("/", 1)
    if sdir.startswith("h250_"):
        return Image.open(H250 / sdir[5:] / "images" / name)
    clip, f = name[:-4].rsplit("_", 1)
    prefix = idx[clip]
    zs = getattr(_tl, "z", None)
    if zs is None:
        zs = _tl.z = {}
    if prefix not in zs:
        zs[prefix] = zipfile.ZipFile(ZIPS[prefix])
    return Image.open(io.BytesIO(zs[prefix].read(f"{prefix}/{clip}/img1/{f}.jpg")))


def build(split, idx):
    names = np.load(SN / f"{split}.npz")["names"]
    rels = ["/".join(n.split("/")[-2:]) if "/" in n else f"{split}/{n}" for n in names]  # frames/ and frames_nb/ names
    for d in {r.split("/")[0] for r in rels}:
        (SN / "frames720" / d).mkdir(parents=True, exist_ok=True)

    def work(rel):
        out = SN / "frames720" / rel
        if not out.exists():
            source(rel, idx).convert("RGB").resize((W7, H7), Image.BILINEAR).save(out, quality=90)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, rels))
    print(split, len(rels), "frames at 1280x720", flush=True)


if __name__ == "__main__":
    idx = clip_index()
    for sp in sys.argv[1:] or SPLITS:
        build(sp, idx)
