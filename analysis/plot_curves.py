"""Plot loss / accuracy / param norm for a run.  Usage: python -m analysis.plot_curves runs/main_s0
Writes runs/<name>/curves.png. Vertical markers come from metrics.summarise, never typed by hand."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import read_metrics, summarise

TRAIN, TEST = "#2a78d6", "#eb6834"          # categorical slots 1, 2 (validated pair)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK2)
    ax.plot(x[-1], y[-1], "o", ms=4, color=color)


def plot(run_dir):
    run_dir = Path(run_dir)
    m, s = read_metrics(run_dir / "metrics.csv"), summarise(run_dir)
    x = m["step"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [3, 3, 2]})
    ax_loss, ax_acc, ax_norm = axes

    for key, c, lab in (("train", TRAIN, "train"), ("test", TEST, "test")):
        ax_loss.plot(x, m[f"{key}_loss"], color=c, lw=2, label=lab)
        end_label(ax_loss, x, m[f"{key}_loss"], lab, c)
        ax_acc.plot(x, m[f"{key}_acc"], color=c, lw=2, label=lab)
    if abs(m["train_acc"][-1] - m["test_acc"][-1]) < 0.05:  # ends coincide: one shared label
        end_label(ax_acc, x, m["test_acc"], "train, test", TEST)
    else:
        end_label(ax_acc, x, m["train_acc"], "train", TRAIN)
        end_label(ax_acc, x, m["test_acc"], "test", TEST)
    ax_loss.set_yscale("log")
    ax_loss.set_ylabel("cross-entropy (float64)", color=INK2)
    ax_acc.set_ylabel("accuracy", color=INK2)
    ax_acc.set_ylim(-0.02, 1.02)
    ax_norm.plot(x, m["param_norm"], color=INK2, lw=2)
    ax_norm.set_ylabel("total param L2 norm", color=INK2)
    ax_norm.set_xlabel("step", color=INK2)

    for step, name in ((s["memorisation_step"], "memorisation"), (s["grokking_step"], "grokking")):
        if step is None:
            continue
        for ax in axes:
            ax.axvline(step, color=MUTED, lw=1, ls="--")
        ax_acc.annotate(f"{name}\nstep {step:,}", (step, 0.5), xytext=(5, 0), textcoords="offset points",
                        fontsize=9, color=INK2, va="center")

    for ax in axes:
        style(ax)
    ax_loss.legend(frameon=False, loc="lower left", fontsize=9, labelcolor=INK2)
    title = f"{s['name']}  (seed {s['seed']}, threshold {s['threshold']})"
    fig.suptitle(title, color=INK, fontsize=12, x=0.07, ha="left")
    fig.tight_layout()
    out = run_dir / "curves.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        plot(d)
