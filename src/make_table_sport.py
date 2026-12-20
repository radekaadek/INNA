"""results/eksperymenty/sport/summary.json (exp_sport.py) -> paper/tables/sports.tex (rows of Table tab:sports).

Learned crop networks: mean over seeds (exp_sport.py groups) of raw players in crop with the sample standard deviation,
smoothed players in crop and headroom.  Cells of a sport that is not in the model's training data are in italics."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPORTS = ("football", "basketball", "volleyball")
ALL = set(SPORTS)
BASE = [("center", "Fixed centre"), ("median_players", "Median of players (GT)"), ("oracle", "Oracle (GT densest window)")]
NETS = [  # group, method, trained-on label, sports in the training data
    ("r18_hist", "ResNet-18 hist", "football", {"football"}),
    ("basketball_r18_hist", "ResNet-18 hist", "basketball", {"basketball"}),
    ("volleyball_r18_hist", "ResNet-18 hist", "volleyball", {"volleyball"}),
    ("all_r18_hist", "ResNet-18 hist", "all three", ALL),
    ("mnv4s_hist", "MobileNetV4-S hist", "football", {"football"}),
    ("basketball_mnv4s_hist", "MobileNetV4-S hist", "basketball", {"basketball"}),
    ("volleyball_mnv4s_hist", "MobileNetV4-S hist", "volleyball", {"volleyball"}),
    None,
    ("loso_nofootball_r18_hist", "ResNet-18 hist", "basketb.\\,+\\,volleyb.", {"basketball", "volleyball"}),
    ("loso_nobasketball_r18_hist", "ResNet-18 hist", "football\\,+\\,volleyb.", {"football", "volleyball"}),
    ("loso_novolleyball_r18_hist", "ResNet-18 hist", "football\\,+\\,basketb.", {"football", "basketball"}),
    None,
    ("yolo11n_coco_zeroshot", "YOLO11n (COCO) + rule", "--", set()),
    ("yolo11n_football_ft", "YOLO11n (fine-tuned) + rule", "football", {"football"}),
]


def num(x, digits=1):
    return f"{100 * x:.{digits}f}".replace("-", "$-$")


def cells(g, unseen, with_sd):
    raw = num(g["raw_mean"]) + (f"\\,{{\\scriptsize$\\pm${num(g['raw_sd'])}}}" if with_sd else "")
    out = [raw, num(g["smooth_mean"]), num(g["headroom_mean"], 0)]
    return [f"\\textit{{{c}}}" for c in out] if unseen else out


def main():
    sc = json.load(open(ROOT / "results" / "eksperymenty" / "sport" / "summary.json"))["sports"]
    lines = []
    for k, n in BASE:
        lines.append(f"{n} & -- & " + " & ".join(c for sp in SPORTS for c in cells(sc[sp]["groups"][k], False, False)) + r" \\")
    lines.append(r"\midrule")
    for e in NETS:
        if e is None:
            lines.append(r"\midrule")
            continue
        k, n, t, trained = e
        gs = [sc[sp]["groups"][k] for sp in SPORTS]
        with_sd = gs[0]["n"] > 1
        lines.append(f"{n} & {t} & " + " & ".join(c for sp, g in zip(SPORTS, gs) for c in cells(g, sp not in trained, with_sd))
                     + r" \\")
    out = ROOT / "paper" / "tables" / "sports.tex"
    out.write_text("\n".join(lines) + "\n\\bottomrule\n")
    print(out.read_text())
    print("seeds per learned network:", {e[0]: sc["football"]["groups"][e[0]]["n"] for e in NETS if e})


if __name__ == "__main__":
    main()
