"""Anti-lock crop policy (experiment, separate from make_short.py): trust the tracked ball only as much as its score.

Most long failures are the tracker locked on a wrong blob, and the score of the chosen candidate separates right from
wrong picks well (AUC ~0.87-0.89 on valid3 / test; static-ness and player proximity do not).  So the window target is a
blend: t * (ball+players policy) + (1 - t) * (players-only policy), with trust t = clip((s - lo) / (hi - lo), 0, 1) of
the chosen score s, median-smoothed over +-w samples within a shot; the camera-path data weight follows t as well.
lo = hi = 0 reproduces the make_short policy.

Result (2026-11-23, ball_dpl_s0, tuned on valid3): the grid picks lo = hi = 0, i.e. no anti-lock.  Any trust blend lowers
ball-in-crop (test 91.8 -> 88.8 for lo 0 / hi 0.3 / w 4, worse for stricter settings), and holding the last confident
ball position instead of falling back to players is neutral (91.7-91.9).  Reason: half of the wrong picks are still
within a crop width of the ball (test: 16.7 % wrong vs 7.6 % far), and the players-only window misses the ball more
often than a low-score ball estimate does.  Not worth adding to make_short.

Evaluation: ball-in-crop and ball-in-crop-with-margin of the make_short pipeline (Viterbi -> policy -> camera path) on
cached candidates; (lo, hi, w) tuned on the validation split per run, test reported once.
Usage: python antilock.py [--valid valid3] [run ...]            (default runs: ball_r18 ball_dpl_s0)
       python antilock.py --video in.mp4 out.mp4 [--ball-run eksperymenty/ball_dpl_s0] [--lo .. --hi .. --w ..]
           (comparison video: make_short policy | anti-lock, same detections)"""
import argparse
import itertools
import json
import pickle

import numpy as np

import make_short as M
import sm_lib as L
import sn_lib as S
from exp_mf import EXP
import exp_mf

DEFAULT = dict(lo=0.0, hi=0.0, w=0)  # = make_short


def trust(est, seq, lo, hi, w):
    s = est[:, 2].copy()
    if w:
        for q in np.unique(seq):
            i = np.flatnonzero(seq == q); p = np.pad(est[i, 2], w, mode="edge")
            s[i] = np.median(np.lib.stride_tricks.sliding_window_view(p, 2 * w + 1), axis=1)
    if hi <= lo:
        return (est[:, 2] > 0).astype(float)
    return np.clip((s - lo) / (hi - lo), 0, 1) * (est[:, 2] > 0)


def centers(hists, est, seq, lo=0.0, hi=0.0, w=0):
    """Crop centres (normalised x) of the make_short pan pipeline with the anti-lock blend."""
    t = trust(est, seq, lo, hi, w)
    cb = np.array([L.clamp_center(v) for v in S.policy_centers(hists, est[:, :2], est[:, 2])])
    cp = np.array([L.clamp_center(v) for v in S.policy_centers(hists, est[:, :2], est[:, 2], use_ball=False)])
    c = t * cb + (1 - t) * cp
    wt = M.PATH["wmiss"] + (1 - M.PATH["wmiss"]) * t
    c = M.camera_path(c, seq, wt, M.PATH["lam1"], M.PATH["lam2"])
    return np.clip(c, L.FRAC / 2, 1 - L.FRAC / 2)


def crop_metrics(d, c):
    vis = d["ball"][:, 0] >= 0; bx = (d["ball"][:, 0] + d["ball"][:, 2]) / 2; dist = np.abs(bx[vis] - c[vis])
    return {"ball_in_crop": float((dist <= L.FRAC / 2).mean()), "ball_in_crop_margin": float((dist <= L.FRAC / 2 - S.MARGIN).mean())}


def evaluate(run, valid):
    exp_mf.VALID = valid; sp = (valid, "test")
    d = {s: S.load(s) for s in sp}; h = {s: exp_mf.player_hists(d[s], s) for s in sp}
    c = exp_mf.cands_of(run, d)
    c = {s: S.filter_static(c[s], d[s]["seq"]) for s in sp}
    summ = json.load(open(EXP / "exp_mf" / ("summary.json" if valid == "valid3" else f"summary_{valid}.json")))
    kw = summ[run]["viterbi_params"]
    est = {s: S.viterbi(c[s], d[s]["seq"], **kw) for s in sp}
    grid = [DEFAULT] + [dict(lo=lo, hi=hi, w=w) for lo, hi, w in itertools.product([0.0, 0.1, 0.2, 0.3], [0.3, 0.5, 0.7, 0.9], [0, 2, 4, 8]) if hi > lo]
    score = lambda m: m["ball_in_crop"] + m["ball_in_crop_margin"]
    res = [(score(crop_metrics(d[valid], centers(h[valid], est[valid], d[valid]["seq"], **g))), g) for g in grid]
    best = max(res, key=lambda x: x[0])[1]
    out = {"params": best}
    for s in sp:
        out[s] = {"make_short": crop_metrics(d[s], centers(h[s], est[s], d[s]["seq"])),
                  "antilock": crop_metrics(d[s], centers(h[s], est[s], d[s]["seq"], **best))}
    return out


def video(src, dst, ball_run, params):
    """Side-by-side: full frame with both windows, make_short crop | anti-lock crop."""
    import subprocess
    import torch
    from PIL import Image, ImageDraw, ImageFont
    IW, IH, fps, dur = M.probe(src)
    step = max(1, round(fps * M.SAMPLE_DT))
    vf = f"select='not(mod(n\\,{step}))',scale={S.W}:{S.H}:flags=bilinear"
    frames = list(M.decode(src, 0, dur, S.W, S.H, vf))
    sd = M.ShotDetector(iter(frames)); _ = [f for f in sd]; seq = sd.seq()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bn, pm = M.load_models(ball_run, "players_sn_r18", dev)
    cands, hists, _ = M.analyse(iter(frames), bn, pm, dev)
    cands = S.filter_static(cands, np.zeros(len(cands), int))
    est = S.viterbi(cands, seq, **M.VITERBI)
    plans = [centers(hists, est, seq), centers(hists, est, seq, **params)]
    tr = trust(est, seq, **params)
    idx = np.arange(len(seq)) * step; jump = set(np.flatnonzero(np.diff(seq) != 0).tolist())

    def at(v, t):
        k = min(t // step, len(v) - 1)
        return (v[k + 1] if t - idx[k] > step / 2 else v[k]) if k in jump else float(np.interp(t, idx, v))

    cw = int(round(IH * 9 / 16)) // 2 * 2
    FH = 648; FW = int(round(IW * FH / IH)) // 2 * 2; CW = int(round(cw * FH / IH)) // 2 * 2; G = 8
    OW, OH = FW + 2 * CW + 3 * G, FH + 60
    FT = "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf"; small = ImageFont.truetype(FT, 20)
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", str(fps), "-i", "-",
                            "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], stdin=subprocess.PIPE)
    COL = [(255, 170, 60), (70, 220, 120)]; LAB = ["OBECNY KADR", "Z OCHRONĄ"]
    for t, f in enumerate(M.decode(src, 0, dur, IW, IH)):
        canvas = Image.new("RGB", (OW, OH), (18, 18, 18)); dr = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(f).resize((FW, FH), Image.BILINEAR), (G // 2, 60)); s = FW / IW
        k = min(t // step, len(seq) - 1)
        if est[k, 2] > 0:
            bx, by = G // 2 + est[k, 0] * FW, 60 + est[k, 1] * FH
            dr.ellipse([bx - 9, by - 9, bx + 9, by + 9], outline=(255, 255, 255), width=3)
        for j, c in enumerate(plans):
            x0 = min(max(at(c, t) * IW - cw / 2, 0), IW - cw)
            dr.rectangle([G // 2 + x0 * s + 2 * j, 62 + 2 * j, G // 2 + (x0 + cw) * s - 2 * j, 60 + FH - 2 - 2 * j], outline=COL[j], width=3)
            crop = Image.fromarray(np.ascontiguousarray(f[:, int(x0):int(x0) + cw])).resize((CW, FH), Image.BILINEAR)
            px = G // 2 + FW + G + j * (CW + G); canvas.paste(crop, (px, 60))
            dr.rectangle([px, 60, px + CW - 1, 60 + FH - 1], outline=COL[j], width=3)
            dr.text((px + CW // 2, 30), LAB[j], fill=COL[j], font=small, anchor="mm")
        bar = int(200 * tr[k])
        dr.text((G, 30), f"{src.split('/')[-1]}  pomarańczowy = obecny  zielony = z ochroną  kółko = piłka wg trackera  zaufanie:", fill=(220, 220, 220), font=small, anchor="lm")
        x1 = G + 830; dr.rectangle([x1, 20, x1 + 200, 40], outline=(200, 200, 200)); dr.rectangle([x1, 20, x1 + bar, 40], fill=COL[1])
        dr.text((x1 + 210, 30), f"t={t / fps:5.1f}s", fill=(220, 220, 220), font=small, anchor="lm")
        enc.stdin.write(np.asarray(canvas).tobytes())
    enc.stdin.close(); enc.wait()
    print("saved", dst, f"| low-trust samples (t<0.5): {100 * (tr < 0.5).mean():.0f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--valid", default="valid3")
    ap.add_argument("--video", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--ball-run", default="eksperymenty/ball_dpl_s0")
    ap.add_argument("--lo", type=float); ap.add_argument("--hi", type=float); ap.add_argument("--w", type=int)
    a = ap.parse_args()
    if a.video:
        video(*a.video, a.ball_run, dict(lo=a.lo, hi=a.hi, w=a.w)); return
    res = {run: evaluate(run, a.valid) for run in (a.runs or ["ball_r18", "ball_dpl_s0"])}
    out = EXP / "antilock"; out.mkdir(exist_ok=True)
    json.dump(res, open(out / f"summary_{a.valid}.json", "w"), indent=1)
    for run, r in res.items():
        print(f"\n{run}  params (tuned on {a.valid}): {r['params']}")
        for s in (a.valid, "test"):
            m, q = r[s]["make_short"], r[s]["antilock"]
            print(f"  {s:8s} ball in crop {100 * m['ball_in_crop']:5.1f} -> {100 * q['ball_in_crop']:5.1f}   "
                  f"with margin {100 * m['ball_in_crop_margin']:5.1f} -> {100 * q['ball_in_crop_margin']:5.1f}")


if __name__ == "__main__":
    main()
