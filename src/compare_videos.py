"""Side-by-side comparison videos of ball networks in the make_short pipeline (cut detection, Viterbi, 1 s look-ahead,
camera path).  Left: the full frame with every network's window and ball estimate; right: each network's 9:16 crop.
Each network gets frames at its own training resolution (best.pt "res") and its Viterbi settings tuned on valid3
(results/eksperymenty/exp_mf/summary.json; make_short.VITERBI if missing).
Usage: python compare_videos.py OUT_DIR VIDEO [VIDEO ...] --runs ball_h250full_s0,eksperymenty/ball_h720_s0 [--labels A,B]"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_short as M
import sm_lib as L
import sn_lib as S

SUMMARY = M.RES / "eksperymenty" / "exp_mf" / "summary.json"
COL = [(255, 170, 60), (70, 160, 255), (80, 230, 120), (230, 90, 200)]
FONT = "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf"


def plan(src, runs, lead=1.0):
    IW, IH, fps, dur = M.probe(src)
    step = max(1, round(fps * M.SAMPLE_DT))
    frames = {}

    def sampled(w, h):
        if (w, h) not in frames:
            frames[(w, h)] = list(M.decode(src, 0, dur, w, h, f"select='not(mod(n\\,{step}))',scale={w}:{h}:flags=bilinear"))
        return frames[(w, h)]

    sd = M.ShotDetector(iter(sampled(S.W, S.H))); _ = [f for f in sd]; seq = sd.seq()
    summ = json.load(open(SUMMARY)) if SUMMARY.exists() else {}
    plans = []
    for run in runs:
        res = M.ball_res(run); fr = sampled(1280, 720) if res == 720 else sampled(S.W, S.H)
        bn, pm = M.load_models(run, "players_sn_r18", "cuda")
        cands, hists, _ = M.analyse(iter(fr), bn, pm, "cuda")
        cands = S.filter_static(cands, np.zeros(len(cands), int))
        kw = summ.get(Path(run).name, {}).get("viterbi_params", M.VITERBI)
        est = S.viterbi(cands, seq, **kw)
        ah = S.lookahead(est, seq, int(round(lead / M.SAMPLE_DT)))
        c = np.array([L.clamp_center(v) for v in S.policy_centers(hists, est[:, :2], est[:, 2], ahead=ah)])
        c = M.camera_path(c, seq, np.where(est[:, 2] > 0.05, 1.0, M.PATH["wmiss"]), M.PATH["lam1"], M.PATH["lam2"])
        plans.append((np.array([L.clamp_center(v) for v in c]), est))
        print(f"  {run}: res {res}, viterbi {kw}, ball estimate on {100 * (est[:, 2] > 0).mean():.0f}% samples", flush=True)
    return (IW, IH, fps, dur, step, seq), plans


def render(src, dst, runs, labels):
    (IW, IH, fps, dur, step, seq), plans = plan(src, runs)
    idx = np.arange(len(seq)) * step; jump = set(np.flatnonzero(np.diff(seq) != 0).tolist())

    def at(v, t):
        k = min(t // step, len(v) - 1)
        return (v[k + 1] if t - idx[k] > step / 2 else v[k]) if k in jump else float(np.interp(t, idx, v))

    N = len(runs); cw = int(round(IH * 9 / 16)) // 2 * 2
    FH = 648; FW = int(round(IW * FH / IH)) // 2 * 2; CW = int(round(cw * FH / IH)) // 2 * 2; G = 8
    OW, OH = FW + N * CW + (N + 1) * G, FH + 60
    small = ImageFont.truetype(FONT, 20)
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", str(fps), "-i", "-",
                            "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)],
                           stdin=subprocess.PIPE)
    for t, f in enumerate(M.decode(src, 0, dur, IW, IH)):
        canvas = Image.new("RGB", (OW, OH), (18, 18, 18)); dr = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(f).resize((FW, FH), Image.BILINEAR), (G // 2, 60)); s = FW / IW
        k = min(t // step, len(seq) - 1)
        for j, (c, est) in enumerate(plans):
            x0 = min(max(at(c, t) * IW - cw / 2, 0), IW - cw)
            dr.rectangle([G // 2 + x0 * s + 2 * j, 62 + 2 * j, G // 2 + (x0 + cw) * s - 2 * j, 60 + FH - 2 - 2 * j], outline=COL[j], width=3)
            if est[k, 2] > 0:
                bx, by = G // 2 + est[k, 0] * FW, 60 + est[k, 1] * FH
                dr.ellipse([bx - 9 - 2 * j, by - 9 - 2 * j, bx + 9 + 2 * j, by + 9 + 2 * j], outline=COL[j], width=3)
            crop = Image.fromarray(np.ascontiguousarray(f[:, int(x0):int(x0) + cw])).resize((CW, FH), Image.BILINEAR)
            px = G // 2 + FW + G + j * (CW + G); canvas.paste(crop, (px, 60))
            dr.rectangle([px, 60, px + CW - 1, 60 + FH - 1], outline=COL[j], width=3)
            dr.text((px + CW // 2, 30), labels[j], fill=COL[j], font=small, anchor="mm")
        dr.text((G, 30), f"{Path(src).name}   kolor ramki = sieć, kółko = piłka wg tej sieci   t={t / fps:5.1f}s", fill=(220, 220, 220), font=small, anchor="lm")
        enc.stdin.write(np.asarray(canvas).tobytes())
    enc.stdin.close(); enc.wait()
    print("saved", dst, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("videos", nargs="+")
    ap.add_argument("--runs", required=True); ap.add_argument("--labels")
    a = ap.parse_args()
    runs = a.runs.split(","); labels = a.labels.split(",") if a.labels else [Path(r).name for r in runs]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for v in a.videos:
        print("==", v, flush=True); render(v, out / Path(v).name, runs, labels)


if __name__ == "__main__":
    main()
