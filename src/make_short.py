"""Render a vertical Short (9:16, default 1080x1920) from a 16:9 football video.

The crop follows the tracked ball (ResNet-18 heatmap + tracker) and covers the most predicted player mass, as in
render_clip_ball.py, but streams the video in two passes (analysis on a sampled low-res copy, then full-res crop) so long
inputs fit in memory.  Clips longer than --max-len are split into equal numbered parts.
--detector yolo uses the 2-class YOLO11n (yolo_sn.py) for both the ball and the players instead.
Defaults: offline Viterbi ball tracker, shot-cut detection (tracking and camera smoothing restart at every cut) and an
optimised camera path (smooth in position, speed and acceleration, solved over the whole shot).  --tracker greedy
--smooth ema_fast --no-cuts gives the earlier behaviour.
--zoom Z (e.g. 1.5) adds a dynamic zoom up to Z: the window tightens around the ball and its nearest players (YOLO11n
player boxes) when play is compact, opens up when it spreads or the ball is lost, and never cuts off the tracked ball.
Usage: make_short.py match.mp4 [-o short.mp4] [--start 1:20 --end 2:40] [--max-len 60] [--preview] [--detector yolo] [--zoom 1.5]"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import sm_lib as L
import sn_lib as S

RES = Path(__file__).resolve().parent.parent / "results"
POSTS = {**L.POST, "ema_fast": dict(alpha=0.6, max_step=0.05)}
SAMPLE_DT = 0.12  # seconds between analysed frames (the models were trained on every 3rd frame at 25 fps)
VITERBI = dict(thr=0.05, lam=0.3, miss=0.2, hold=8)  # tuned for ball_h720aug_s0 on valid3 (exp_mf.py); fallback when exp_mf/summary.json lacks the run
GREEDY = dict(thr=0.1, hold=16)  # greedy settings tuned on validation (fallback when results/sn_eval.json is missing)
# camera path: weight of the target where the ball is lost, penalties on speed and acceleration; picked on the validation
# clips (best ball-in-crop among settings at most as jerky as ema_fast)
PATH = dict(wmiss=0.5, lam1=1.0, lam2=30.0)
# dynamic zoom (--zoom): k nearest players framed with the ball, margin (frame-height units), zoom/height smoothing factor
# (x PATH penalties), ball guard (frame-height units) and its smoothing sigma (samples).  Picked on the validation clips;
# test: ball in crop 90.4 -> 90.0%, players 13% larger on screen at --zoom 1.5 (zoom > 1.05 in 61% of the time).
ZOOM = dict(k=3, margin=0.04, fz=30.0, guard=0.02, sig=4)
# shot cut between two samples: mean grey-level change of a 64x36 thumbnail or hue/saturation histogram change above
# these values.  On the 49 SN test clips concatenated: no false cut in 12 201 transitions, 83% of clip boundaries found.
CUT_PIX, CUT_HIST = 0.075, 0.15


class ShotDetector:
    """Wraps the sampled-frame generator and records, per sample, whether a shot cut precedes it."""

    def __init__(self, frames):
        self.frames, self.cut, self.prev = frames, [], None

    def __iter__(self):
        for f in self.frames:
            im = Image.fromarray(f)
            th = np.asarray(im.convert("L").resize((64, 36), Image.BILINEAR), np.float32) / 255
            hsv = np.asarray(im.resize((128, 72), Image.BILINEAR).convert("HSV"))
            h = np.histogram2d(hsv[..., 0].ravel(), hsv[..., 1].ravel(), bins=(16, 8), range=((0, 256), (0, 256)))[0].ravel()
            h /= h.sum()
            if self.prev is None:
                self.cut.append(False)
            else:
                self.cut.append(bool(np.abs(th - self.prev[0]).mean() > CUT_PIX or 0.5 * np.abs(h - self.prev[1]).sum() > CUT_HIST))
            self.prev = th, h
            yield f

    def seq(self):
        return np.cumsum(self.cut)


def camera_path(target, seq, weight, lam1, lam2, tol=1e-10, max_iter=3000):
    """Per shot: argmin_x sum w_t (x_t - target_t)^2 + lam1 sum (x_t+1 - x_t)^2 + lam2 sum (x_t+1 - 2 x_t + x_t-1)^2.
    The normal equations are a symmetric positive definite banded system; solved by conjugate gradients (numpy only)."""
    out = np.array(target, np.float64)

    def d1t(y):  # transpose of np.diff
        return np.concatenate([[-y[0]], -np.diff(y), [y[-1]]])

    for s in np.unique(seq):
        i = np.flatnonzero(seq == s)
        if len(i) < 3:
            continue
        w, b = weight[i], weight[i] * out[i]
        A = lambda x: w * x + lam1 * d1t(np.diff(x)) + lam2 * d1t(d1t(np.diff(x, 2)))
        x = out[i].copy(); r = b - A(x); p = r.copy(); rs = r @ r; stop = tol * (b @ b)
        for _ in range(max_iter):
            if rs <= stop:
                break
            Ap = A(p); a = rs / (p @ Ap); x += a * p; r -= a * Ap; rn = r @ r
            p = r + rn / rs * p; rs = rn
        out[i] = x
    return out


def _per_shot(x, seq, fn):
    out = np.array(x, np.float64)
    for s in np.unique(seq):
        i = np.flatnonzero(seq == s)
        out[i] = fn(out[i])
    return out


def zoom_plan(est, boxes, cx, seq, zmax, k=ZOOM["k"], margin=ZOOM["margin"], fz=ZOOM["fz"], guard=ZOOM["guard"], sig=ZOOM["sig"]):
    """Window height 1/z and centre (cx, cy) per sample, normalised frame coordinates (window width FRAC/z).
    Target zoom: tightest 9:16 window around the tracked ball and its k nearest players (+ margin), no zoom when the ball
    is lost.  Zoom and height are smoothed fz times more strongly than the pan.  Ball guard: z is capped (min-filter +
    Gaussian, so the cap stays smooth) at the zoom that keeps the tracked ball `guard` inside the smoothed window."""
    n, ar = len(est), 0.5625  # frame height / frame width
    ok = est[:, 2] > 0.05
    tz, ty = np.ones(n), np.full(n, 0.5)
    for t in np.flatnonzero(ok):
        bx, by = est[t, :2]; x1, x2, y1, y2 = bx - 0.004, bx + 0.004, by - 0.007, by + 0.007
        b = boxes[t]
        if len(b):
            pc = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
            near = b[np.argsort(np.hypot(pc[:, 0] - bx, (pc[:, 1] - by) * ar))[:k]]
            x1, x2 = min(x1, near[:, 0].min()), max(x2, near[:, 2].max()); y1, y2 = min(y1, near[:, 1].min()), max(y2, near[:, 3].max())
        hx, hy = (x2 - x1) / 2 + margin * ar, (y2 - y1) / 2 + margin
        tz[t] = np.clip(min(S.FRAC / (2 * hx), 1 / (2 * hy)), 1, zmax); ty[t] = (y1 + y2) / 2
    w = np.where(ok, 1.0, PATH["wmiss"])
    cy = camera_path(ty, seq, w, PATH["lam1"] * fz, PATH["lam2"] * fz)
    z = np.clip(np.exp(camera_path(np.log(tz), seq, np.ones(n), PATH["lam1"] * fz, PATH["lam2"] * fz)), 1, zmax)
    zx = S.FRAC / 2 / np.maximum(np.abs(est[:, 0] - cx) + guard * ar, 1e-6)
    zy = 0.5 / np.maximum(np.abs(est[:, 1] - cy) + guard, 1e-6)
    cap = np.minimum(z, np.where(ok, np.minimum(zx, zy), zmax)); r = int(2 * sig) + 1
    kern = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2); kern /= kern.sum()
    erode = lambda v: np.lib.stride_tricks.sliding_window_view(np.pad(v, r, mode="edge"), 2 * r + 1).min(1)
    blur = lambda v: np.convolve(np.pad(v, r, mode="edge"), kern, "valid")
    z = np.clip(np.minimum(z, _per_shot(_per_shot(cap, seq, erode), seq, blur)), 1, zmax)
    return np.clip(cx, S.FRAC / (2 * z), 1 - S.FRAC / (2 * z)), np.clip(cy, 1 / (2 * z), 1 - 1 / (2 * z)), z


def seconds(s):
    """'90', '1:30' or '0:01:30.5' -> seconds."""
    if s is None:
        return None
    v = 0.0
    for p in str(s).split(":"):
        v = v * 60 + float(p)
    return v


def probe(src):
    p = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                            "stream=width,height,r_frame_rate:format=duration", "-of", "json", src]))
    s = p["streams"][0]; num, den = map(int, s["r_frame_rate"].split("/"))
    return s["width"], s["height"], num / den, float(p["format"]["duration"])


def decode(src, start, dur, w, h, vf=None):
    """Yield (h, w, 3) uint8 frames of [start, start+dur)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", src]
    cmd += ["-vf", vf, "-fps_mode", "passthrough"] if vf else []
    p = subprocess.Popen(cmd + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while len(buf := p.stdout.read(n)) == n:
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.stdout.close(); p.wait()


def load_models(ball_run, players_run, dev):
    bn = S.BallNet(pretrained=False)
    bn.load_state_dict(torch.load(RES / ball_run / "best.pt", map_location="cpu")["state"])
    ck = torch.load(RES / players_run / "best.pt", map_location="cpu"); c = ck["cfg"]
    pm = L.CropNet(c["backbone"], c["head"], c["two_frame"], pretrained=False)
    pm(L.prep(np.zeros((2, 252, 448, 3), np.uint8), None, False, "cpu"))  # materialise the lazy layers
    pm.load_state_dict(ck["state"])
    return bn.to(dev).eval(), pm.to(dev).eval()


def ball_res(ball_run):
    """Frame height the ball network was trained at (504 = 896x504, 720 = 1280x720; train_ball_mf.py --res)."""
    return torch.load(RES / ball_run / "best.pt", map_location="cpu").get("res", 504)


def viterbi_params(ball_run):
    """Viterbi settings tuned on valid3 for this ball network (results/eksperymenty/exp_mf/summary.json), else VITERBI."""
    p = RES / "eksperymenty" / "exp_mf" / "summary.json"
    return json.load(open(p)).get(Path(ball_run).name, {}).get("viterbi_params", VITERBI) if p.exists() else VITERBI


def tracker_params(ball_run):
    """Tracker threshold / hold tuned on validation by evaluate_sn.py, else the defaults of track_ball."""
    p = RES / "sn_eval.json"
    if p.exists():
        for k, v in json.load(open(p))["systems"].items():
            if k.startswith(f"{ball_run}|") and "tracker" in v:
                return v["tracker"]
    return GREEDY


def yolo_players(m, batch, dev, conf=0.25):
    """YOLO11n (class 0 = player) on RGB frames -> per frame an (n, 4) array of normalised xyxy player boxes."""
    out = []
    for r in m.predict([f[..., ::-1] for f in batch], imgsz=896, conf=conf, verbose=False, device=0 if dev == "cuda" else dev):
        b, c = r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy()
        out.append(b[c == 0].astype(np.float32))
    return out


@torch.no_grad()
def analyse(frames, bn, pm, dev, bs=8, ym=None):
    """Sampled 896x504 frames -> ball candidates (top-5 heatmap peaks), player-density histograms and, when a YOLO model
    `ym` is given (needed for zoom), player boxes."""
    cands, hists, boxes, batch = [], [], [], []

    def flush():
        if ym is not None:
            boxes.extend(yolo_players(ym, batch, dev))
        x = torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).float() / 255
        hm = bn((x - L.MEAN.to(dev)) / L.STD.to(dev)).sigmoid()
        pk = (hm == F.max_pool2d(hm, 3, 1, 1)).float() * hm
        B, _, h, w = pk.shape
        sc, ix = pk.view(B, -1).topk(5, dim=1)
        cands.extend([((int(j) % w + 0.5) / w, (int(j) // w + 0.5) / h, float(s)) for s, j in zip(sc[k], ix[k])] for k in range(B))
        small = np.stack([np.asarray(Image.fromarray(f).resize((448, 252), Image.BILINEAR)) for f in batch])
        hists.append(pm(L.prep(small, None, False, dev)).float().softmax(-1).cpu().numpy())
        batch.clear()

    for f in frames:
        batch.append(f)
        if len(batch) == bs:
            flush()
    if batch:
        flush()
    return cands, np.concatenate(hists), boxes if ym is not None else None


def analyse_yolo(frames, weights, dev, bs=8, conf_ball=0.05, conf_player=0.25):
    """Same outputs as analyse() from the 2-class (player, ball) YOLO11n, as in evaluate_sn.yolo_outputs."""
    from ultralytics import YOLO
    from sm_data import BINS, density
    m = YOLO(weights); cands, hists, boxes, batch = [], [], [], []

    def flush():
        for r in m.predict([f[..., ::-1] for f in batch], imgsz=896, conf=min(conf_ball, conf_player), verbose=False,
                           device=0 if dev == "cuda" else dev):  # Ultralytics expects BGR arrays
            b, c, s = r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
            pl = b[(c == 0) & (s >= conf_player)]
            boxes.append(pl.astype(np.float32))
            hists.append(density((pl[:, 0] + pl[:, 2]) / 2) if len(pl) else np.zeros(BINS, np.float32))
            bl = [((x[0] + x[2]) / 2, (x[1] + x[3]) / 2, float(sc)) for x, sc in zip(b[c == 1], s[c == 1])]
            cands.append(sorted(bl, key=lambda t: -t[2])[:5])
        batch.clear()

    for f in frames:
        batch.append(f)
        if len(batch) == bs:
            flush()
    if batch:
        flush()
    return cands, np.stack(hists) if hists else np.zeros((0, BINS), np.float32), boxes


def encoder(path, cw, h, ow, oh, fps, src, a_start, a_dur, crf):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{cw}x{h}", "-r", str(fps), "-i", "-",
         "-ss", str(a_start), "-t", str(a_dur), "-i", src, "-map", "0:v", "-map", "1:a?",
         "-vf", f"scale={ow}:{oh}:flags=lanczos", "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", str(path)], stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("-o", "--out", help="output .mp4 (default: <video>_short.mp4); parts get _1, _2, ... suffixes")
    ap.add_argument("--start", help="start time (s or [h:]m:s), default 0")
    ap.add_argument("--end", help="end time (s or [h:]m:s), default end of video")
    ap.add_argument("--max-len", type=float, default=60, help="split into parts of at most this many seconds (0 = no split)")
    ap.add_argument("--size", default="1080x1920", help="output WxH")
    ap.add_argument("--smooth", default="path", choices=["path", *POSTS],
                    help="path: optimised offline camera path (default); others: causal EMA presets")
    ap.add_argument("--tracker", choices=["viterbi", "greedy"],
                    help="ball tracker (default: viterbi for r18, greedy for yolo; the Viterbi costs are tuned per ball network on valid3, exp_mf.py)")
    ap.add_argument("--lead", type=float, default=1.0,
                    help="look-ahead in seconds: the window also keeps where the tracked ball will be this much later "
                         "(shows where a shot or long pass goes; 0 = off)")
    ap.add_argument("--lead-push", action="store_true",
                    help="when the ball now and the ball ahead do not fit together, lean towards the ball ahead (more aggressive)")
    ap.add_argument("--no-cuts", action="store_true", help="treat the whole input as one shot (no cut detection)")
    ap.add_argument("--zoom", type=float, default=1.0,
                    help="maximum dynamic zoom (1 = off; 1.5 recommended for 1080p input, higher zoom softens the picture). "
                         "Frames the ball and its nearest players, detected with YOLO11n")
    ap.add_argument("--detector", default="r18", choices=["r18", "yolo"],
                    help="r18: ResNet-18 ball heatmap + player histogram networks; yolo: 2-class YOLO11n for both")
    ap.add_argument("--ball-run", default="ball_h720aug_s0",
                    help="ball network folder in results/ (ball_h720aug_s0: 1280x720 input + H250 data + weather / light / camera "
                         "augmentation, best; ball_h250full_s0: previous default, 896x504; ball_r18: original)")
    ap.add_argument("--players-run", default="players_sn_r18")
    ap.add_argument("--yolo-weights", default=str(RES / "yolo11n_sn" / "train" / "weights" / "best.pt"))
    ap.add_argument("--preview", action="store_true", help="also write <out>_preview.mp4 (full frame with the crop window)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    IW, IH, fps, total = probe(a.video)
    if abs(IW / IH - 16 / 9) > 0.02:
        print(f"warning: input is {IW}x{IH}, the models were trained on 16:9 frames")
    start = seconds(a.start) or 0.0
    dur = (seconds(a.end) if a.end else total) - start
    if dur <= 0:
        raise SystemExit("empty time range")
    ow, oh = map(int, a.size.lower().split("x"))
    out = Path(a.out) if a.out else Path(a.video).with_name(Path(a.video).stem + "_short.mp4")
    step = max(1, round(fps * SAMPLE_DT))

    # pass 1: sampled analysis at the ball network's resolution
    aw, ah = (1280, 720) if a.detector == "r18" and ball_res(a.ball_run) == 720 else (S.W, S.H)  # ball network input size
    vf = f"select='not(mod(n\\,{step}))',scale={aw}:{ah}:flags=bilinear"
    sampled = ShotDetector(decode(a.video, start, dur, aw, ah, vf))
    zoom = a.zoom > 1.0
    if a.detector == "yolo":
        cands, hists, boxes = analyse_yolo(sampled, a.yolo_weights, a.device)
    else:
        ym = None
        if zoom:
            from ultralytics import YOLO
            ym = YOLO(a.yolo_weights)
        cands, hists, boxes = analyse(sampled, *load_models(a.ball_run, a.players_run, a.device), a.device, ym=ym)
    if not cands:
        raise SystemExit("no frames decoded")
    whole = np.zeros(len(cands), int)
    seq = whole if a.no_cuts else sampled.seq()  # shots: tracking and smoothing restart at each cut
    cands = S.filter_static(cands, whole)  # overlay statistics over the whole input (a short shot could lose a still ball)
    tracker = a.tracker or ("greedy" if a.detector == "yolo" else "viterbi")
    if tracker == "viterbi":
        trk = viterbi_params(a.ball_run); est = S.viterbi(cands, seq, **trk)
    else:
        trk = tracker_params("ball_yolo11n" if a.detector == "yolo" else a.ball_run)
        est = S.track_ball(cands, seq, thr=trk["thr"], hold=trk["hold"])
    ahead = S.lookahead(est, seq, int(round(a.lead / SAMPLE_DT))) if a.lead > 0 else None
    c = np.array([L.clamp_center(v) for v in S.policy_centers(hists, est[:, :2], est[:, 2], ahead=ahead, push=a.lead_push)])
    if a.smooth == "path":
        c = camera_path(c, seq, np.where(est[:, 2] > 0.05, 1.0, PATH["wmiss"]), PATH["lam1"], PATH["lam2"])
    else:
        c = L.smooth(c, seq, **POSTS[a.smooth])
    c = np.array([L.clamp_center(v) for v in c])
    cy, z = np.full(len(c), 0.5), np.ones(len(c))
    if zoom:
        c, cy, z = zoom_plan(est, boxes, c, seq, a.zoom)
    idx = np.arange(len(c)) * step
    jump = set(np.flatnonzero(np.diff(seq) != 0).tolist())  # no interpolated pan across a cut: frames take the nearest sample there
    print(f"{len(c)} sampled frames ({dur:.1f} s at {fps:.2f} fps), {len(jump) + 1} shot(s), ball estimate on "
          f"{100 * (est[:, 2] > 0).mean():.0f}%, tracker {tracker} {trk}, smoothing {a.smooth}"
          + (f", zoom mean {z.mean():.2f} / max {z.max():.2f}" if zoom else ""), flush=True)

    def at(v, t):
        k = min(t // step, len(v) - 1)
        return (v[k + 1] if t - idx[k] > step / 2 else v[k]) if k in jump else float(np.interp(t, idx, v))

    # pass 2: full-resolution crop, split into parts of at most max_len seconds
    cw = min(int(round(IH * 9 / 16)) // 2 * 2, IW // 2 * 2)
    n_parts = max(1, int(np.ceil(dur / a.max_len - 1e-6))) if a.max_len > 0 else 1
    per = int(np.ceil(dur * fps / n_parts))  # equal-length parts, so there is no short leftover tail
    paths = [out] if n_parts == 1 else [out.with_name(f"{out.stem}_{i + 1}{out.suffix}") for i in range(n_parts)]
    vert = prev = None
    for t, f in enumerate(decode(a.video, start, dur, IW, IH)):
        if t % per == 0:
            for q in (vert, prev):
                if q:
                    q.stdin.close(); q.wait()
            k = t // per; a0 = start + t / fps; ad = min(per / fps, dur - t / fps)
            # with zoom the crop is resampled straight to the output size (one sub-pixel resampling, no zoom stepping)
            vert = encoder(paths[k], *((ow, oh) if zoom else (cw, IH)), ow, oh, fps, a.video, a0, ad, a.crf)
            if a.preview:
                prev = encoder(paths[k].with_name(paths[k].stem + "_preview.mp4"), IW, IH, IW // 2 * 2, IH // 2 * 2, fps, a.video, a0, ad, 23)
        if zoom:
            zt = at(z, t); wh, ww = IH / zt, cw / zt
            x0 = min(max(at(c, t) * IW - ww / 2, 0), IW - ww); y0 = min(max(at(cy, t) * IH - wh / 2, 0), IH - wh)
            s = oh / wh  # output pixels per input pixel
            crop = cv2.warpAffine(f, np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]]), (ow, oh), flags=cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_REPLICATE)
            vert.stdin.write(crop.tobytes())
        else:
            x0 = int(min(max(at(c, t) * IW - cw / 2, 0), IW - cw))
            vert.stdin.write(np.ascontiguousarray(f[:, x0:x0 + cw]).tobytes())
        if prev:
            xa, xb = int(x0), int(x0 + (ww if zoom else cw)); ya, yb = (int(y0), int(y0 + wh)) if zoom else (0, IH)
            p = (f * 0.35).astype(np.uint8); p[ya:yb, xa:xb] = f[ya:yb, xa:xb]
            cv2.rectangle(p, (xa, ya), (xb - 1, yb - 1), (255, 0, 0), 4)
            prev.stdin.write(p.tobytes())
    for q in (vert, prev):
        if q:
            q.stdin.close(); q.wait()
    print("saved", *paths)


if __name__ == "__main__":
    main()
