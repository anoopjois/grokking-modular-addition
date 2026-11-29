"""Overlay runs across seeds, one column per weight decay.
Usage: python -m analysis.plot_seeds runs/main_s0 runs/wd1_s* runs/wd0_s* --out results/seeds_overlay.png

Rows: test accuracy, train/test loss (log), total param norm. Colour follows the seed (same seed, same
colour in every panel). Dashed grey lines mark each run's computed grokking_step."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analysis.plot_curves import INK, INK2, MUTED, SURFACE, style
from metrics import read_metrics, summarise

SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical slots 1-5, validated


def end_labels(ax, items, frac=0.03):
    """items: [(x, y, label)]. Labels whose end values lie within frac of the y-axis range
    (about one label height) share one annotation."""
    lo, hi = ax.get_ylim()
    tol = frac * (hi - lo)
    merged = []
    for x, y, lab in sorted(items, key=lambda t: t[1]):
        if merged and abs(y - merged[-1][1]) < tol:
            merged[-1][2].append(lab)
        else:
            merged.append([x, y, [lab]])
    for x, y, labs in merged:
        ax.annotate(",".join(labs), (x, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)


def plot(run_dirs, out):
    runs = []
    for d in map(Path, run_dirs):
        cfg = json.loads((d / "config.json").read_text())
        runs.append((cfg, read_metrics(d / "metrics.csv"), summarise(d)))
    wds = sorted({c["wd"] for c, _, _ in runs}, reverse=True)
    fig, axes = plt.subplots(3, len(wds), figsize=(6.5 * len(wds), 9), sharex=True, squeeze=False,
                             facecolor=SURFACE, gridspec_kw={"height_ratios": [3, 3, 2]})
    for j, wd in enumerate(wds):
        ax_acc, ax_loss, ax_norm = axes[:, j]
        group = sorted([r for r in runs if r[0]["wd"] == wd], key=lambda r: r[0]["seed"])
        acc_ends, norm_ends = [], []
        for cfg, m, s in group:
            c = SEED_COLORS[cfg["seed"] % len(SEED_COLORS)]
            x = m["step"]
            ax_acc.plot(x, m["test_acc"], color=c, lw=1.8)
            acc_ends.append((x[-1], m["test_acc"][-1], f"s{cfg['seed']}"))
            ax_loss.plot(x, m["test_loss"], color=c, lw=1.8)
            ax_loss.plot(x, m["train_loss"], color=c, lw=1, ls=":")
            ax_norm.plot(x, m["param_norm"], color=c, lw=1.8)
            norm_ends.append((x[-1], m["param_norm"][-1], f"s{cfg['seed']}"))
            if s["grokking_step"] is not None:
                for ax in (ax_acc, ax_loss, ax_norm):
                    ax.axvline(s["grokking_step"], color=MUTED, lw=0.8, ls="--")
        ax_acc.set_ylim(-0.02, 1.02)
        end_labels(ax_acc, acc_ends)
        end_labels(ax_norm, norm_ends)
        ax_acc.set_title(f"weight decay {wd}  ({len(group)} seeds)", loc="left", fontsize=11, color=INK)
        ax_acc.set_ylim(-0.02, 1.02)
        ax_loss.set_yscale("log")
        ax_norm.set_xlabel("step", color=INK2)
        if j == 0:
            ax_acc.set_ylabel("test accuracy", color=INK2)
            ax_loss.set_ylabel("loss (solid test, dotted train)", color=INK2)
            ax_norm.set_ylabel("total param L2 norm", color=INK2)
        for ax in (ax_acc, ax_loss, ax_norm):
            style(ax)
    seeds = sorted({c["seed"] for c, _, _ in runs})
    handles = [Line2D([], [], color=SEED_COLORS[s % len(SEED_COLORS)], lw=2, label=f"seed {s}") for s in seeds]
    handles.append(Line2D([], [], color=MUTED, lw=0.8, ls="--", label="grokking_step"))
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle("Seed overlay", color=INK, fontsize=12, x=0.04, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", default="results/seeds_overlay.png")
    a = ap.parse_args()
    plot(a.run_dirs, a.out)
