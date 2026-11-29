"""Apply one of the fixed robustness corruptions (augment.CORRUPTIONS: fog, dark evening, harsh sun, overcast, stand
shadow, ...) to a whole video, for side-by-side comparison videos under bad conditions (compare_videos.py).  Fog field
is fixed over the clip (same seed every frame); sensor noise changes per frame.  "cień trybuny" is rendered as a
stand-roof shadow attached to the pitch: its edge is defined in the coordinates of the first frame of each shot and
follows the camera (global frame-to-frame similarity from tracked corners, RANSAC; reset at cuts), with a slightly
uneven roof-line edge, soft penumbra, bluish skylight in the shadow and warmer sunlight outside.
Usage: python corrupt_video.py SRC DST "ostre słońce" """
import random
import subprocess
import sys

import numpy as np
import cv2
import torch

import augment as A
import make_short as M

SW, SH = 480, 270  # motion estimation / shadow mask resolution


class StandShadow:
    """Stand-roof shadow over the near side of the pitch that moves with the scene when the camera pans / zooms."""

    def __init__(self, W, H, seed=0):
        r = np.random.default_rng(seed)
        self.W, self.H, self.prev, self.Hc = W, H, None, np.eye(3)
        self.y = 0.52 * SH; self.slope = r.uniform(0.05, 0.12) * r.choice([-1, 1])
        self.waves = [(r.uniform(0.004, 0.008) * SH, r.uniform(0.25, 0.45) * SW, r.uniform(0, 6.28)),
                      (r.uniform(0.001, 0.003) * SH, r.uniform(0.04, 0.08) * SW, r.uniform(0, 6.28))]  # roof line, supports
        gx, gy = np.meshgrid(np.arange(SW, dtype=np.float32) + 0.5, np.arange(SH, dtype=np.float32) + 0.5)
        self.grid = np.stack([gx, gy], -1).reshape(-1, 1, 2)
        self.shade = np.float32([0.50, 0.55, 0.66]); self.sun = np.float32([1.10, 1.06, 0.98])

    def motion(self, g):
        """Update self.Hc (first frame of the shot -> current frame, mask resolution); reset at a cut."""
        if self.prev is not None:
            p0 = cv2.goodFeaturesToTrack(self.prev, 400, 0.01, 6)
            ok = False
            if p0 is not None and len(p0) >= 20:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(21, 21), maxLevel=3)
                st = st.ravel() == 1
                if st.sum() >= 20:
                    # similarity (pan / tilt / zoom / roll) instead of a full homography: no shear / perspective drift
                    As, inl = cv2.estimateAffinePartial2D(p0[st], p1[st], method=cv2.RANSAC, ransacReprojThreshold=1.5)
                    ok = As is not None and inl.mean() > 0.4
                    Hs = np.vstack([As, [0, 0, 1]]) if ok else None
            self.Hc = Hs @ self.Hc if ok else np.eye(3)
        self.prev = g

    def edge(self, x):
        return self.y + self.slope * (x - SW / 2) + sum(a * np.sin(2 * np.pi * x / per + ph) for a, per, ph in self.waves)

    def __call__(self, f):
        self.motion(cv2.cvtColor(cv2.resize(f, (SW, SH), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
        q = cv2.perspectiveTransform(self.grid, np.linalg.inv(self.Hc)).reshape(SH, SW, 2)  # current pixel -> first frame
        z = np.sqrt(abs(np.linalg.det(self.Hc[:2, :2])))  # zoom since the first frame: penumbra scales with it
        m = 1 / (1 + np.exp(-(q[..., 1] - self.edge(q[..., 0])) * z / 0.8))  # 1 = shadow (near side, below the edge)
        m = cv2.resize(m.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)[..., None]
        x = f.astype(np.float32) / 255
        x = x * (m * self.shade + (1 - m) * self.sun)
        return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    src, dst, corr = sys.argv[1:4]
    geom, photo = A.CORRUPTIONS[corr]
    IW, IH, fps, dur = M.probe(src)
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{IW}x{IH}", "-r", str(fps), "-i", "-",
                            "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "17", "-pix_fmt", "yuv420p", dst], stdin=subprocess.PIPE)
    still = "mgła" in corr
    sh = StandShadow(IW, IH) if corr == "cień trybuny" else None
    for t, f in enumerate(M.decode(src, 0, dur, IW, IH)):
        if sh:
            enc.stdin.write(sh(f).tobytes()); continue
        if geom:
            f, _ = A.warp(f, np.full(4, -1.0, np.float32), A.homography(IW, IH, **geom))
        if photo:
            x = photo(torch.from_numpy(np.array(f)).permute(2, 0, 1).float() / 255, IW, IH, random.Random(0 if still else t))
            f = (x.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
        enc.stdin.write(np.ascontiguousarray(f).tobytes())
    enc.stdin.close(); enc.wait()
    print("saved", dst, flush=True)


if __name__ == "__main__":
    main()
