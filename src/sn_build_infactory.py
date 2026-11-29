"""infactory-ai/ball-tracking (Hugging Face, CC BY-NC 4.0, Infactory) -> our sample format, as an extra test set.

54 clips of consecutive frames (7152) from Serie A broadcasts (2018 HD 1280x720 and archive SD 720x608), ball boxes
(YOLO, model-mined + pseudo-labelled + manually verified, so some label noise) or no ball.  Not SoccerNet.
Download: huggingface_hub.snapshot_download('infactory-ai/ball-tracking', repo_type='dataset', local_dir='data/ext/infactory').
SD frames are padded with black to 16:9 (the networks expect 16:9) and labels shifted accordingly; then resized to
896x504 into data/sn/frames/inf/ and 1280x720 into data/sn/frames720/inf/.  data/sn/inf.npz: names, ball (first box, -1 = no ball), seq (clip), seqs, frame,
sd (bool), replay (= False, for eval_h250).  Usage: python sn_build_infactory.py"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from sn_build import ROOT, SN, W, H

SRC = ROOT / "data" / "ext" / "infactory" / "data"


def main():
    rows = []
    for vis in ("visible", "not_visible"):
        for f in os.listdir(SRC / vis):
            if f.endswith(".jpg"):
                u, fr = f[:-4].rsplit("_", 1); rows.append((u, int(fr), SRC / vis / f))
    rows.sort(); clips = sorted({r[0] for r in rows}); ci = {c: i for i, c in enumerate(clips)}
    out = SN / "frames" / "inf"; out.mkdir(parents=True, exist_ok=True)
    out7 = SN / "frames720" / "inf"; out7.mkdir(parents=True, exist_ok=True)  # 1280x720 copy for --res 720 networks

    def work(r):
        u, fr, p = r; im = Image.open(p).convert("RGB"); w, h = im.size
        tw = max(w, round(h * 16 / 9)); th = max(h, round(w * 9 / 16)); ox, oy = (tw - w) // 2, (th - h) // 2
        name = f"{u[:8]}_{fr:06d}.jpg"
        if not (out / name).exists():
            c = Image.new("RGB", (tw, th)); c.paste(im, (ox, oy)); c.resize((W, H), Image.BILINEAR).save(out / name, quality=90)
        if not (out7 / name).exists():
            c = Image.new("RGB", (tw, th)); c.paste(im, (ox, oy)); c.resize((1280, 720), Image.BILINEAR).save(out7 / name, quality=90)
        ball = [-1.0] * 4; lab = p.with_suffix(".txt")
        if lab.exists():
            for line in lab.read_text().splitlines():
                q = line.split()
                if len(q) >= 5 and q[0] == "0":
                    x, y, bw, bh = map(float, q[1:5])
                    x, y, bw, bh = (x * w + ox) / tw, (y * h + oy) / th, bw * w / tw, bh * h / th
                    ball = [x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2]; break
        return f"frames/inf/{name}", ball, ci[u], fr, w < 1000

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(work, rows))
    np.savez(SN / "inf.npz", names=np.array([r[0] for r in res]), ball=np.array([r[1] for r in res], np.float32),
             seq=np.array([r[2] for r in res]), seqs=np.array(clips), frame=np.array([r[3] for r in res]),
             sd=np.array([r[4] for r in res]), replay=np.zeros(len(res), bool))
    b = np.array([r[1] for r in res])
    print("inf", len(res), "frames,", len(clips), "clips, ball in", f"{100 * (b[:, 0] >= 0).mean():.1f}%, SD frames", sum(r[4] for r in res))


if __name__ == "__main__":
    main()
