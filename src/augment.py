"""Weather / lighting / camera augmentation for the ball network (train_ball_mf.py --aug) and fixed corruptions for the
robustness test (eval_robust.py).

Camera (geom): small change of the broadcast camera, a homography of the full frame: rotation, zoom, vertical
keystone (camera tilted up / down: far side narrower or wider) and horizontal shear; edges replicated (no black corners,
no mirrored ball).  The ball centre is mapped with the same homography (dropped when it leaves the frame).
Weather / light (photo), on a crop in [0, 1] with its position in the full frame:
  - fog: haze of the atmospheric scattering model I = J t + A (1 - t), denser towards the top of the full frame (far side
    of the pitch, stands), patchy (smooth random field), light grey airlight A;
  - light: exposure (darker evening / brighter sun), gamma, contrast, saturation, white balance (warm sun, cool overcast);
  - sun and shadow: a stadium-roof shadow, a half-plane with a soft edge, darker and bluish, the sunlit side brighter;
  - sensor noise (more in the dark).
Image arrays are (H, W, 3*k) uint8 (geom) or torch (3*k, h, w) float (photo); the same parameters for all k frames."""
import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

P = dict(geom=0.5, fog=0.3, light=0.8, shadow=0.25, noise=0.2)  # probability of each augmentation per training sample


def homography(W, H, rot=0.0, zoom=1.0, tilt=0.0, shear=0.0):
    """3x3 homography about the frame centre: rotation (deg), zoom, keystone tilt (top edge width change, fraction),
    horizontal shear (fraction of the width per frame height)."""
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = src.copy(); dst[0, 0] += tilt * W / 2; dst[1, 0] -= tilt * W / 2  # top edge narrower (tilt > 0) or wider
    dst[:2, 0] += shear * H / 2; dst[2:, 0] -= shear * H / 2
    K = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    c, s = math.cos(math.radians(rot)) * zoom, math.sin(math.radians(rot)) * zoom
    A = np.array([[c, -s, (1 - c) * W / 2 + s * H / 2], [s, c, -s * W / 2 + (1 - c) * H / 2], [0, 0, 1]])
    return A @ K


def warp(im, b, Hm):
    """Apply homography Hm to the frame stack and the ball box b (normalised x0, y0, x1, y1; -1 = none)."""
    h, w = im.shape[:2]
    out = np.concatenate([cv2.warpPerspective(np.ascontiguousarray(im[..., i:i + 3]), Hm, (w, h), flags=cv2.INTER_LINEAR,
                                              borderMode=cv2.BORDER_REPLICATE) for i in range(0, im.shape[2], 3)], 2)
    if b[0] < 0:
        return out, b
    p = Hm @ np.array([(b[0] + b[2]) / 2 * w, (b[1] + b[3]) / 2 * h, 1.0]); x, y = p[0] / p[2] / w, p[1] / p[2] / h
    if not (0 <= x < 1 and 0 <= y < 1):
        return out, np.full(4, -1.0, np.float32)
    z = math.sqrt(abs(np.linalg.det(Hm[:2, :2])))
    hw, hh = (b[2] - b[0]) * z / 2, (b[3] - b[1]) * z / 2
    return out, np.float32([x - hw, y - hh, x + hw, y + hh])


def geom(im, b, rng):
    h, w = im.shape[:2]
    Hm = homography(w, h, rot=rng.uniform(-5, 5), zoom=math.exp(rng.uniform(math.log(0.8), math.log(1.25))),
                    tilt=rng.uniform(-0.12, 0.12), shear=rng.uniform(-0.06, 0.06))
    return warp(im, b, Hm)


def fog(x, y0, H, density, rng, patchy=True, color=None):
    """x: (C, h, w) in [0, 1], rows y0 .. y0+h of a full frame of height H.  density = haze (1 - t) at the top edge."""
    C, h, w = x.shape
    yn = (y0 + torch.arange(h, dtype=torch.float32)) / H  # 0 = top (far side), 1 = bottom (near side)
    d = (1.15 - yn).clamp(min=0.15)[:, None].expand(h, w)  # depth proxy
    if patchy:  # smooth multiplicative field, about 4 x 7 blobs over a full frame
        g = torch.from_numpy(np.float32(np.random.default_rng(rng.randrange(1 << 30)).uniform(0.6, 1.4, (1, 1, 5, 8))))
        d = d * F.interpolate(g, size=(h, w), mode="bicubic", align_corners=True)[0, 0].clamp(0.3, 1.8)
    beta = -math.log(1 - density) / 1.15
    t = torch.exp(-beta * d)[None]
    A = torch.tensor(color if color is not None else [rng.uniform(0.72, 0.9)] * 3).view(3, 1, 1).repeat(C // 3, 1, 1)
    if color is None:
        A = A + torch.tensor([-0.01, 0.0, rng.uniform(0.0, 0.04)]).view(3, 1, 1).repeat(C // 3, 1, 1)
    return (x * t + A * (1 - t)).clamp(0, 1)


def light(x, gain=1.0, gamma=1.0, contrast=1.0, sat=1.0, wb=(1.0, 1.0, 1.0)):
    C = x.shape[0]
    x = x.clamp(1e-4, 1) ** gamma * gain
    x = x * torch.tensor(wb, dtype=torch.float32).view(3, 1, 1).repeat(C // 3, 1, 1)
    v = x.view(C // 3, 3, *x.shape[1:])
    grey = v.mean(1, keepdim=True)
    v = grey + (v - grey) * sat
    v = v.mean((1, 2, 3), keepdim=True) + (v - v.mean((1, 2, 3), keepdim=True)) * contrast
    return v.reshape(x.shape).clamp(0, 1)


def shadow(x, x0, y0, W, H, ang, off, dark=0.6, sun=1.15, soft=6.0):
    """Half-plane shadow over the full frame (line at angle `ang` deg through the point at fraction `off` of the frame
    diagonal from the centre), soft edge of `soft` px; the shadowed side darker and bluish, the other side `sun`."""
    C, h, w = x.shape
    yy, xx = torch.meshgrid(y0 + torch.arange(h, dtype=torch.float32), x0 + torch.arange(w, dtype=torch.float32), indexing="ij")
    nx, ny = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    s = ((xx - W / 2) * nx + (yy - H / 2) * ny) - off * math.hypot(W, H) / 2
    m = torch.sigmoid(s / soft)[None]  # 1 = shadow
    tint = torch.tensor([dark * 0.95, dark, dark * 1.08]).view(3, 1, 1).repeat(C // 3, 1, 1)
    return (x * (m * tint + (1 - m) * sun)).clamp(0, 1)


def noise(x, sigma, rng):
    g = torch.Generator().manual_seed(rng.randrange(1 << 30))
    return (x + torch.randn(x.shape, generator=g) * sigma).clamp(0, 1)


def photo(x, x0, y0, W, H, rng):
    """Random weather / light for a training crop (x0, y0 = crop position in the W x H full frame)."""
    dark = False
    if rng.random() < P["fog"]:
        x = fog(x, y0, H, rng.uniform(0.15, 0.7), rng)
    if rng.random() < P["light"]:
        g = math.exp(rng.uniform(math.log(0.45), math.log(1.6))); dark = g < 0.7
        t = rng.uniform(-0.08, 0.08)  # warm (+) / cool (-)
        x = light(x, gain=g, gamma=math.exp(rng.uniform(-0.35, 0.35)), contrast=rng.uniform(0.7, 1.3),
                  sat=rng.uniform(0.6, 1.4), wb=(1 + t, 1.0, 1 - t))
    if rng.random() < P["shadow"]:
        x = shadow(x, x0, y0, W, H, ang=rng.uniform(0, 360), off=rng.uniform(-0.6, 0.6), dark=rng.uniform(0.4, 0.75),
                   sun=rng.uniform(1.0, 1.3), soft=rng.uniform(1.0, 12.0) * W / 1280)
    if rng.random() < P["noise"] or dark:
        x = noise(x, rng.uniform(0.005, 0.03 if dark else 0.015), rng)
    return x


# fixed corruptions for eval_robust.py: name -> (geometric homography args or None, photometric function or None)
CORRUPTIONS = {
    "czysty": (None, None),
    "mgła lekka": (None, lambda x, W, H, r: fog(x, 0, H, 0.35, r)),
    "mgła gęsta": (None, lambda x, W, H, r: fog(x, 0, H, 0.6, r)),
    "mgła b. gęsta (poza tr.)": (None, lambda x, W, H, r: fog(x, 0, H, 0.8, r)),
    "ciemno (wieczór)": (None, lambda x, W, H, r: noise(light(x, gain=0.45, gamma=1.3, contrast=0.9), 0.02, r)),
    "ostre słońce": (None, lambda x, W, H, r: light(x, gain=1.5, gamma=0.85, contrast=0.85, sat=1.2, wb=(1.06, 1.0, 0.94))),
    "pochmurno": (None, lambda x, W, H, r: light(x, gain=0.8, contrast=0.75, sat=0.65, wb=(0.95, 1.0, 1.06))),
    "cień trybuny": (None, lambda x, W, H, r: shadow(x, 0, 0, W, H, ang=r.choice([70, 110, 250, 290]), off=0.0, dark=0.5, sun=1.2,
                                                         soft=4 * W / 1280)),
    "obrót 5°": (dict(rot=5.0), None),
    "pochylenie kamery": (dict(tilt=0.12), None),
    "oddalenie (zoom 0.8)": (dict(zoom=0.8), None),
}
