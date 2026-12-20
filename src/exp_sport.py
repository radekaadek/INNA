"""Cross-sport evaluation of the player-driven crop models (SportsMOT football, basketball, volleyball).

Every SportsMOT crop network in results/ (cfg data == 'sm'; trained on one sport or on all three) is evaluated on the
held-out test split of every sport (official SportsMOT val videos, 15 per sport), next to the ground-truth baselines
(fixed centre, mean / median of players, oracle) and YOLO11n + the densest-window rule (COCO zero-shot and the
football fine-tuned weights).  YOLO runs here on the cached 448x252 frames (evaluate_sm.py uses 640x360 files), so
its football numbers can differ slightly from Table results.tex.
Headroom = (model - fixed centre) / (oracle - fixed centre) on raw players in crop: the share of the gap between a
fixed crop and the oracle that a system closes, comparable across sports.
Seeds: runs named <base>, <base>_s1, <base>_s2 ... are also summarised as one group (mean and sample standard deviation
over seeds, key 'groups').
Output: results/eksperymenty/sport/summary.json and tables on stdout.
Usage: python exp_sport.py [--sports football,basketball,volleyball] [--no-yolo]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

import sm_data as D
import sm_lib as L

RES = Path(__file__).resolve().parent.parent / "results"
OUT = RES / "eksperymenty" / "sport"
POSTS = ("raw", "ema_lim")


def base_name(run):
    return re.sub(r"_s\d+$", "", run)


def groups(sc):
    """Mean and sample sd over the seeds of each run group (raw / smoothed players in crop, headroom)."""
    by = {}
    for k, v in sc.items():
        by.setdefault(base_name(k), []).append(v)
    out = {}
    for g, vs in by.items():
        vals = {"raw": [v["raw"]["players_in_crop"] for v in vs], "smooth": [v["ema_lim"]["players_in_crop"] for v in vs],
                "headroom": [v["headroom"] for v in vs]}
        out[g] = {"n": len(vs), **{f"{k}_mean": float(np.mean(x)) for k, x in vals.items()},
                  **{f"{k}_sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0 for k, x in vals.items()}}
    return out


def crop_models():
    out = {}
    for p in sorted(RES.glob("*/best.pt")):
        if not (p.parent / "train_log.json").exists():
            continue
        c = torch.load(p, map_location="cpu").get("cfg")
        if c and c.get("data", "sm") == "sm":
            out[p.parent.name] = (p, c)
    return out


def net_centers(path, cfg, test):
    ck = torch.load(path, map_location="cuda")
    m = L.CropNet(cfg["backbone"], cfg["head"], cfg["two_frame"], pretrained=False).cuda()
    m(L.prep(test["images"][:2], test["prev"][:2], cfg["two_frame"]))  # materialise the lazy layers
    m.load_state_dict(ck["state"])
    return L.predict_centers(m, test)


def yolo_centers(weights, test, conf=0.25):
    from ultralytics import YOLO
    model, centers = YOLO(weights), []
    for i in range(0, len(test["images"]), 32):
        batch = [im[..., ::-1].copy() for im in test["images"][i:i + 32]]  # RGB cache -> BGR for ultralytics
        for r in model.predict(batch, imgsz=640, conf=conf, classes=[0], verbose=False, device=0):
            b = r.boxes.xyxyn.cpu().numpy()
            centers.append(D.oracle_center((b[:, 0] + b[:, 2]) / 2) if len(b) else 0.5)
    return np.array(centers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sports", default=",".join(D.SPORTS))
    ap.add_argument("--no-yolo", action="store_true")
    a = ap.parse_args()
    sports = a.sports.split(",")
    models = crop_models()
    yolos = {} if a.no_yolo else {"yolo11n_coco_zeroshot": "yolo11n.pt"}
    ft = RES / "yolo11n_sm" / "train" / "weights" / "best.pt"
    if ft.exists() and not a.no_yolo:
        yolos["yolo11n_football_ft"] = str(ft)
    res = {"models": {k: {"sport": c.get("sport", "football"), "backbone": c["backbone"], "head": c["head"],
                          "two_frame": c["two_frame"], "seed": c.get("seed", 0)} for k, (_, c) in models.items()},
           "sports": {}}
    for sp in sports:
        test = L.load_split("test", sp)
        systems = dict(L.baselines(test))
        for name, (p, c) in models.items():
            systems[name] = net_centers(p, c, test)
        for name, w in yolos.items():
            systems[name] = yolo_centers(w, test)
        sc = {k: {p: L.score(test, v, p) for p in POSTS} for k, v in systems.items()}
        lo, hi = sc["center"]["raw"]["players_in_crop"], sc["oracle"]["raw"]["players_in_crop"]
        for k in sc:
            sc[k]["headroom"] = (sc[k]["raw"]["players_in_crop"] - lo) / (hi - lo)
        res["sports"][sp] = {"n_frames": int(len(test["seq"])), "n_videos": int(len(test["seqs"])), "scores": sc,
                             "groups": groups(sc)}
        print(f"{sp}: {len(test['seq'])} frames, {len(test['seqs'])} videos", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)

    names = list(res["sports"][sports[0]]["scores"])
    print("\nplayers in crop, raw / ema_lim (%), headroom (% of the centre->oracle gap closed), jitter raw (% width)")
    print(f"{'system':26s}" + "".join(f"{sp:>30s}" for sp in sports))
    for n in names:
        row = f"{n:26s}"
        for sp in sports:
            s = res["sports"][sp]["scores"][n]
            row += f"{100 * s['raw']['players_in_crop']:9.1f}{100 * s['ema_lim']['players_in_crop']:7.1f}" \
                   f"{100 * s['headroom']:7.0f}{100 * s['raw']['jitter']:7.1f}"
        print(row)
    gnames = list(res["sports"][sports[0]]["groups"])
    print("\nseed groups: n, players in crop raw mean +- sd, smoothed mean, headroom mean (%)")
    print(f"{'group':26s}" + "".join(f"{sp:>30s}" for sp in sports))
    for g in gnames:
        row = f"{g:26s}"
        for sp in sports:
            s = res["sports"][sp]["groups"][g]
            row += f"{s['n']:4d}{100 * s['raw_mean']:8.1f}+-{100 * s['raw_sd']:3.1f}{100 * s['smooth_mean']:7.1f}" \
                   f"{100 * s['headroom_mean']:6.0f}"
        print(row)
    print("saved", OUT / "summary.json")


if __name__ == "__main__":
    main()
