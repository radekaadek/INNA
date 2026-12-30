"""Lightweight ball networks (run_light.sh) -> paper/tables/light_ball.tex (rows of Table tab:light).

Sources: results/eksperymenty/exp_mf/summary.json (SN test: Viterbi offline / causal recall, small-ball hit, ball in
crop), h250/summary_h250_test.json (strongest-peak hit and false alarms on H250 test) and latency.json
(exp_latency.py).  Every column is the mean over the seeds that exist for a configuration."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "results" / "eksperymenty"
ROWS = [  # run prefix, encoder, input height
    ("ball_h720aug", "ResNet-18", 720),
    ("ball_h720aug_mnv3l", "MobileNetV3-L", 720),
    ("ball_h720aug_mnv4s", "MobileNetV4-S", 720),
    None,
    ("ball_h504aug", "ResNet-18", 504),
    ("ball_h504aug_mnv4s", "MobileNetV4-S", 504),
]
SIZE = {720: "$720{\\times}1280$", 504: "$504{\\times}896$"}


def main():
    mf = json.load(open(EXP / "exp_mf" / "summary.json"))
    h = json.load(open(EXP / "h250" / "summary_h250_test.json"))
    lat = json.load(open(EXP / "latency.json"))
    lines = []
    for row in ROWS:
        if row is None:
            lines.append("\\midrule"); continue
        pre, enc, res = row
        runs = [f"{pre}_s{s}" for s in range(5) if f"{pre}_s{s}" in mf and f"{pre}_s{s}" in h and f"{pre}_s{s}" in lat]
        m = lambda f: 100 * np.mean([f(r) for r in runs])
        t = lambda r: mf[r]["test"]
        cells = [enc, SIZE[res], str(len(runs)), f"{lat[runs[0]]['params_M']:.1f}",
                 f"{np.mean([lat[r]['gpu_ms'] for r in runs]):.1f}", f"{np.mean([lat[r]['cpu_ms'] for r in runs]):.0f}",
                 f"{m(lambda r: t(r)['viterbi']['ball_recall']):.1f}", f"{m(lambda r: t(r)['causal']['ball_recall']):.1f}",
                 f"{m(lambda r: t(r)['small_hit']):.1f}", f"{m(lambda r: t(r)['ball_in_crop']):.1f}",
                 f"{m(lambda r: h[r]['top1']):.1f}", f"{m(lambda r: h[r]['false_alarm_no_ball']):.1f}"]
        lines.append(" & ".join(cells) + " \\\\")
        print(pre, runs)
    out = ROOT / "paper" / "tables" / "light_ball.tex"
    out.write_text("\n".join(lines + ["\\bottomrule"]) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
