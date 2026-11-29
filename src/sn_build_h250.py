"""SoccerNet_v3_H250 (Moutselos & Maglogiannis 2023, Zenodo 7808511, CC BY 4.0) -> our ball-sample format.

19,786 long-shot broadcast frames from 400 SoccerNet games (6 European leagues, 2014-2017; no overlap with the
SN-Tracking games, which are 2019 Swiss Super League), YOLO labels with class 0 = ball.  Single images, not sequences.
Download YOLO.zip into data/ext/h250/ and unzip there.  Frames are resized to 896x504 into data/sn/frames/h250_<split>/;
data/sn/h250_<split>.npz has names (relative to data/sn), ball (first ball box, -1 if none), seq (game index), seqs
(game names), replay (frame from a replay, file name <action>_<k>.jpg).  Usage: python sn_build_h250.py"""
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from sn_build import ROOT, SN, W, H

SRC = ROOT / "data" / "ext" / "h250" / "YOLO"


def build(split):
    out = SN / "frames" / f"h250_{split}"; out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in (SRC / split / "images").iterdir() if p.suffix == ".jpg")

    def work(p):
        if not (out / p.name).exists():
            Image.open(p).convert("RGB").resize((W, H), Image.BILINEAR).save(out / p.name, quality=90)
        ball = [-1.0] * 4
        lab = SRC / split / "labels" / (p.stem + ".txt")
        for line in (lab.read_text().splitlines() if lab.exists() else []):
            q = line.split()
            if len(q) >= 5 and q[0] == "0":
                x, y, w, h = map(float, q[1:5]); ball = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]; break
        return p.name, ball

    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(work, files))
    games = sorted({re.sub(r"_\d+(_\d+)?\.jpg$", "", n) for n, _ in rows})
    gi = {g: i for i, g in enumerate(games)}
    names = np.array([f"frames/h250_{split}/{n}" for n, _ in rows])
    np.savez(SN / f"h250_{split}.npz", names=names, ball=np.array([b for _, b in rows], np.float32),
             seq=np.array([gi[re.sub(r"_\d+(_\d+)?\.jpg$", "", n)] for n, _ in rows]), seqs=np.array(games),
             replay=np.array([bool(re.search(r"_\d+_\d+\.jpg$", n)) for n, _ in rows]),
             frame=np.zeros(len(rows), int))
    print(f"h250_{split}", len(rows), "images,", len(games), "games, ball in", f"{100 * np.mean([b[0] >= 0 for _, b in rows]):.1f}%", flush=True)


if __name__ == "__main__":
    for sp in ("train", "valid", "test"):
        build(sp)
