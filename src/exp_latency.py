"""Latency of the ball networks: one full frame at the network's own resolution (896x504 or 1280x720), batch 1, fp32.

Per run: parameters, median GPU time (CUDA, synchronised) and median CPU time with 4 threads, forward pass only
(heatmap; peak extraction and tracking are cheap in comparison).  All runs are measured on the same machine in one
process, so only the ratios between runs carry over to other hardware.
Output: results/eksperymenty/latency.json and a table on stdout.
Usage: python exp_latency.py run [run ...]   (run = folder with best.pt in results/ or results/eksperymenty/)"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import sn_lib as S

RES = Path(__file__).resolve().parent.parent / "results"
EXP = RES / "eksperymenty"
OUT = EXP / "latency.json"
SIZE = {504: (504, 896), 720: (720, 1280)}


def run_dir(run):
    return RES / run if (RES / run / "best.pt").exists() else EXP / run


@torch.no_grad()
def median_ms(model, x, n, warm, cuda):
    for _ in range(warm):
        model(x)
    ts = []
    for _ in range(n):
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter(); model(x)
        if cuda:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def main():
    runs = sys.argv[1:]
    res = json.load(open(OUT)) if OUT.exists() else {}
    for run in runs:
        ck = torch.load(run_dir(run) / "best.pt", map_location="cpu")
        r = ck.get("res", 504); h, w = SIZE[r]
        m = S.load_ballnet(ck).eval()
        x = torch.rand(1, 3, h, w)
        torch.set_num_threads(4)
        cpu = median_ms(m, x, 20, 3, False)
        m = m.cuda(); torch.backends.cudnn.benchmark = True
        gpu = median_ms(m, x.cuda(), 100, 20, True)
        res[run] = {"backbone": ck.get("backbone", "resnet18"), "res": r, "params_M": sum(p.numel() for p in m.parameters()) / 1e6,
                    "gpu_ms": gpu, "cpu_ms": cpu, "gpu": torch.cuda.get_device_name(0)}
        print(f"{run:28s} {res[run]['backbone']:13s} {r:4d}  {res[run]['params_M']:6.2f} M  GPU {gpu:6.1f} ms  CPU {cpu:7.1f} ms", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
