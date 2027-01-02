"""results/sm_eval.json + train logs -> paper/tables/results.tex and paper/figs/*.pdf"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import sm_lib as L
import sm_data as D
import yolo_sm
from evaluate_sm import NAMES

RES = D.ROOT / "results"
PAPER = D.ROOT / "paper"
NAMES = {**NAMES, "yolo11n_coco_zeroshot": "YOLO11n (COCO, zero-shot) + rule", "yolo11n_finetuned": "YOLO11n (fine-tuned) + rule"}
BASE = {"center": "Fixed centre", "mean_players": "Mean of players (GT)", "median_players": "Median of players (GT)",
        "oracle": "Oracle (GT densest window)"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def pct(x):
    return f"{100 * x:.1f}"


def table(ev):
    rows = []
    for k, v in ev["baselines"].items():
        s, e = v["scores"]["raw"], v["scores"]["ema_lim"]
        rows.append((BASE[k], "--", "--", "--", s, e))
    rows.append(None)
    for k, v in sorted(ev["models"].items(), key=lambda kv: -kv[1]["scores"]["ema_lim"]["players_in_crop"]):
        rows.append((NAMES.get(k, k), f"{v['params_M']:.1f}", f"{v['gpu_ms']:.1f}", f"{v['cpu_ms']:.1f}",
                     v["scores"]["raw"], v["scores"]["ema_lim"]))
    lines = []
    for r in rows:
        if r is None:
            lines.append("\\midrule"); continue
        n, p, g, c, s, e = r
        lines.append(f"{n} & {p} & {g} & {c} & {pct(s['players_in_crop'])} & {pct(e['players_in_crop'])} & "
                     f"{pct(s['center_mae'])} & {pct(s['jitter'])} & {pct(e['jitter'])} \\\\")
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables" / "results.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")


def fig_tradeoff(ev):
    """Every point is named on the plot; the three seeds of ResNet-18 hist share one name."""
    blue, orange, green = "#0072B2", "#D55E00", "#009E73"
    sty = {"MobileNetV4-S hist": ("MobileNetV4-S", blue, "o", (8.6, 47.1), "left"), "MobileNetV3 hist": ("MobileNetV3-L", blue, "o", (13.9, 47.95), "right"),
           "ResNet-18 hist": ("ResNet-18 (3 seeds)", blue, "o", (42, 46.3), "center"), "ResNet-18 hist (seed 1)": (None, blue, "o", None, None),
           "ResNet-18 hist (seed 2)": (None, blue, "o", None, None), "ResNet-18 hist, 2-frame": ("ResNet-18, 2 frames", blue, "o", (34.4, 49.4), "center"),
           "YOLO11n (fine-tuned) + rule": ("YOLO11n, fine-tuned", orange, "s", (19.3, 45.7), "right"),
           "YOLO11n (COCO, zero-shot) + rule": ("YOLO11n, not fine-tuned", orange, "s", (19.8, 44.6), "right"),
           "ResNet-18 reg": ("ResNet-18", green, "^", (35.5, 42.45), "left")}
    fig, ax = plt.subplots(figsize=(3.4, 2.9)); fs = 7
    for k, v in ev["models"].items():
        txt, c, m, pos, ha = sty[NAMES.get(k, k)]; p = (v["cpu_ms"], 100 * v["scores"]["ema_lim"]["players_in_crop"])
        ax.scatter(*p, c=c, marker=m, s=24, ec="white", lw=0.4, zorder=3)
        if txt:
            lead = dict(arrowstyle="-", color="0.6", lw=0.6, shrinkA=0, shrinkB=3, relpos=(0.5, 0) if "2 frames" in txt else (1, 0.5)) if "YOLO" in txt or "2 frames" in txt else None
            ax.annotate(txt, p, xytext=pos, fontsize=fs, ha=ha, va="center", arrowprops=lead)
    for k, ls, txt in (("oracle", "--", "Oracle, smoothed"), ("center", ":", "Fixed centre")):
        y = 100 * ev["baselines"][k]["scores"]["ema_lim"]["players_in_crop"]
        ax.axhline(y, ls=ls, c="0.5", lw=0.8); ax.text(6.3, y + 0.25, txt, fontsize=fs, color="0.3", va="bottom")
    for c, m, n in ((blue, "o", "64 strips"), (green, "^", "single number"), (orange, "s", "player detector")):
        ax.scatter([], [], c=c, marker=m, s=24, label=n)
    ax.set_xscale("log"); ax.set_xlim(6, 68); ax.set_ylim(37, 50.5)
    ax.set_xticks([8, 10, 15, 20, 30, 50], ["8", "10", "15", "20", "30", "50"]); ax.minorticks_off()
    ax.set_xlabel("CPU time per frame [ms] (4 threads, log scale)"); ax.set_ylabel("Players in crop [%]")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=fs, frameon=False, loc="upper center", ncol=3, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(PAPER / "figs" / "tradeoff.pdf"); plt.close(fig)


def best_model(ev):
    return max((k for k in ev["models"] if k.startswith(("r18", "mnv"))), key=lambda k: ev["models"][k]["scores"]["ema_lim"]["players_in_crop"])


def fig_traj(ev, test):
    k = best_model(ev)
    c = np.array(ev["models"][k]["centers"]); seq = test["seq"]
    cs = L.smooth(c, seq, **L.POST["ema_lim"])
    s = int(np.unique(seq)[0]); m = seq == s
    t = test["frame"][m] / 25
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.plot(t, 1280 * test["center"][m], c="gray", lw=0.8, label="oracle")
    ax.plot(t, 1280 * c[m], c="C1", lw=0.8, label=f"{NAMES.get(k, k)} (raw)")
    ax.plot(t, 1280 * cs[m], c="C0", lw=1.2, label="+ EMA & pan limit")
    ax.set_xlabel("time [s]"); ax.set_ylabel("crop centre x [px]"); ax.legend(fontsize=5.5, frameon=False, ncol=1)
    fig.tight_layout(); fig.savefig(PAPER / "figs" / "trajectory.pdf"); plt.close(fig)


def fig_qual(ev, test):
    k = best_model(ev)
    c = L.smooth(np.array(ev["models"][k]["centers"]), test["seq"], **L.POST["ema_lim"])
    idx = [int(i) for i in np.linspace(len(c) * 0.08, len(c) * 0.92, 3)]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.5))
    for ax, i in zip(axs, idx):
        name = f"{test['seqs'][test['seq'][i]]}_{test['frame'][i]:06d}.jpg"
        ax.imshow(Image.open(yolo_sm.YD / "test" / "images" / name)); W = yolo_sm.YW
        for ctr, col in ((test["center"][i], "lime"), (c[i], "red")):
            ax.add_patch(plt.Rectangle(((ctr - L.FRAC / 2) * W, 0), L.FRAC * W, yolo_sm.YH, fill=False, ec=col, lw=1.4))
        ax.axis("off")
    fig.tight_layout(pad=0.2); fig.savefig(PAPER / "figs" / "qualitative.pdf"); plt.close(fig)


def fig_curves():
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for d in sorted(RES.glob("*/train_log.json")):
        lg = json.load(open(d))
        if "val_players_in_crop" not in lg["log"][0]:
            continue
        ax.plot([r["epoch"] for r in lg["log"]], [100 * r["val_players_in_crop"] for r in lg["log"]], lw=1,
                label=NAMES.get(d.parent.name, d.parent.name))
    ax.set_xlabel("epoch"); ax.set_ylabel("val players in crop [%]"); ax.legend(fontsize=5, frameon=False)
    fig.tight_layout(); fig.savefig(PAPER / "figs" / "curves.pdf"); plt.close(fig)


def main():
    (PAPER / "figs").mkdir(parents=True, exist_ok=True)
    ev = json.load(open(RES / "sm_eval.json")); test = L.load_split("test")
    table(ev); fig_tradeoff(ev); fig_traj(ev, test); fig_qual(ev, test); fig_curves()
    print("report written; best model:", best_model(ev))


if __name__ == "__main__":
    main()
