"""Progress measures (Nanda et al. 2023, sec. 5): excluded and restricted loss across checkpoints.

Usage (run analysis.fourier first; it supplies the key frequencies):
    python -m analysis.progress runs/main_s0 --fourier_json results/fourier.json --out_dir results
    python -m analysis.progress runs/main_s0 --key_freqs 3 5 23 36 42 --out_dir results

Definitions
-----------
* Logits L[a, b, c] are computed at the '=' position over ALL p^2 inputs, in the model's own float32
  forward pass (exactly as in training), then cast to float64.
* For each key frequency k, d_k[a, b, c] = cos(2 pi k (a + b - c) / p). These directions are mutually
  orthogonal over the full (a, b, c) grid. Projections are taken over the full grid; losses are then
  evaluated on the TRAINING set only.
* GLOBAL projection (as in Nanda et al.): one scalar coefficient per key frequency,
  coeff_k = <L, d_k> / <d_k, d_k>, with the inner product summed over all p^3 (a, b, c) entries.
  It is NOT a separate projection per (a, b) pair.
  restricted logits = sum_k coeff_k d_k;  excluded logits = L - restricted logits.
* restricted loss is evaluated on the training set (used by the departure rules) and also on the test
  set. Because the coefficients are global, the two should be about equal.
* Key frequencies (default): the intersection of the embed, unembed and neuron key sets in
  fourier.json, so only frequencies that all three components agree on are used. The same set is
  used at every checkpoint.

Null control: N_CONTROLS sets of len(keys) non-key frequencies (fixed RNG seed). For each, the
excluded loss is recomputed. "control ratio" = max over control sets of control_excluded / train_loss.

Departure rules (FACTOR = 2, with 10 also reported to show sensitivity):
* excluded departs: first checkpoint where excluded_loss / train_loss >= FACTOR * control ratio, i.e.
  removing the key frequencies hurts the training loss FACTOR times more than removing a random
  equal-sized set of frequencies. (A raw rule, excluded_loss >= FACTOR * train_loss, is also reported as
  excluded_raw_departs_x*. On main_s0 a random set alone reached about 2.07x, so the raw x2 rule is
  not specific to the key frequencies.)
* restricted departs: first checkpoint where restricted_loss <= ln(p) / FACTOR, i.e. the key-frequency
  directions alone cut the loss of a uniform guess (ln p) by FACTOR.
* test loss departs: first logged step after the test-loss peak where test_loss <= peak / FACTOR.
* test accuracy moves: first logged step with test_acc >= 0.1, and >= 0.5 (both reported).
* excluded_loss_min_step (no threshold): the checkpoint where the excluded loss is lowest, after which it rises.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from analysis.fourier import available_steps
from analysis.plot_curves import INK, INK2, MUTED, SURFACE, TEST, TRAIN, style
from data import make_dataset, make_split
from metrics import read_metrics
from model import Transformer

FACTORS = (2, 10)
N_CONTROLS = 3
CONTROL_SEED = 0
EXCLUDED, RESTRICTED = "#1baf7a", "#6250d6"  # categorical slots 3 and 7 (validated with slots 1-2)


def key_freq_directions(p, keys):
    """[K, p*p, p] float64 tensor of cos(2 pi k (a + b - c) / p), rows ordered (a, b) as make_dataset."""
    a = torch.arange(p, dtype=torch.float64).repeat_interleave(p)[:, None]
    b = torch.arange(p, dtype=torch.float64).repeat(p)[:, None]
    c = torch.arange(p, dtype=torch.float64)[None, :]
    return torch.stack([torch.cos(2 * math.pi * k * (a + b - c) / p) for k in keys])


def split_logits(L, D):
    """L: [p*p, p] float64, D: [K, p*p, p]. Global projection: one coefficient per direction (shape [K]),
    fitted over the whole (a, b, c) grid. Returns (restricted, excluded) logits."""
    coeff = torch.einsum("knc,nc->k", D, L) / (D ** 2).sum(dim=(1, 2))  # [K]
    restricted = torch.einsum("k,knc->nc", coeff, D)
    return restricted, L - restricted


def ce(logits, labels):
    return F.cross_entropy(logits, labels).item()


@torch.no_grad()
def progress_measures(run_dir, keys):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    p = cfg["p"]
    tokens, labels = make_dataset(p)
    train_idx, test_idx = make_split(p, cfg["frac_train"], cfg["resolved_data_seed"])
    D = key_freq_directions(p, keys)
    rng = np.random.default_rng(CONTROL_SEED)
    others = [k for k in range(1, (p - 1) // 2 + 1) if k not in keys]
    control_sets = [sorted(rng.choice(others, len(keys), replace=False).tolist()) for _ in range(N_CONTROLS)]
    control_D = [key_freq_directions(p, cs) for cs in control_sets]
    model = Transformer(p, cfg["d_model"], cfg["n_heads"], cfg["d_head"], cfg["d_mlp"]).eval()
    csv = read_metrics(run_dir / "metrics.csv")
    csv_train_loss = dict(zip(csv["step"].tolist(), csv["train_loss"].tolist()))
    csv_test_loss = dict(zip(csv["step"].tolist(), csv["test_loss"].tolist()))

    rows = []
    for s in available_steps(run_dir):
        model.load_state_dict(torch.load(run_dir / "checkpoints" / f"step_{s:06d}.pt")["model_state"])
        L = model(tokens)[:, -1].to(torch.float64)
        restricted, excluded = split_logits(L, D)
        y = labels[train_idx]
        row = {"step": s, "train_loss": ce(L[train_idx], y),
               "restricted_loss": ce(restricted[train_idx], y), "excluded_loss": ce(excluded[train_idx], y)}
        yt = labels[test_idx]
        row["test_loss"] = ce(L[test_idx], yt)
        row["restricted_loss_test"] = ce(restricted[test_idx], yt)
        if s in csv_train_loss:  # same float32 forward as training -> must reproduce metrics.csv
            assert math.isclose(row["train_loss"], csv_train_loss[s], rel_tol=1e-6), (s, row, csv_train_loss[s])
            assert math.isclose(row["test_loss"], csv_test_loss[s], rel_tol=1e-6), (s, row, csv_test_loss[s])
        row["control_excluded_losses"] = [ce(split_logits(L, Dc)[1][train_idx], y) for Dc in control_D]
        rows.append(row)
    return rows, csv, p, control_sets


def first_step(steps, mask):
    idx = np.flatnonzero(mask)
    return int(steps[idx[0]]) if len(idx) else None


def departures(rows, csv, p):
    s = np.array([r["step"] for r in rows])
    tr = np.array([r["train_loss"] for r in rows])
    ex = np.array([r["excluded_loss"] for r in rows])
    rs = np.array([r["restricted_loss"] for r in rows])
    ctrl = np.array([max(r["control_excluded_losses"]) for r in rows]) / tr
    cs, tl, ta = csv["step"], csv["test_loss"], csv["test_acc"]
    peak = int(np.argmax(tl))
    after_peak = np.arange(len(tl)) >= peak
    out = {"max_control_ratio": float(ctrl.max()), "step_of_max_control_ratio": int(s[np.argmax(ctrl)]),
           "excluded_loss_min_step": int(s[np.argmin(ex)]),  # threshold-free: where excluded loss turns upward
           "test_loss_peak_step": int(cs[peak]),
           "test_acc_ge_0.1": first_step(cs, ta >= 0.1), "test_acc_ge_0.5": first_step(cs, ta >= 0.5)}
    for f in FACTORS:
        out[f"excluded_departs_x{f}"] = first_step(s, ex / tr >= f * ctrl)
        out[f"excluded_raw_departs_x{f}"] = first_step(s, ex >= f * tr)
        out[f"restricted_departs_x{f}"] = first_step(s, rs <= math.log(p) / f)
        out[f"test_loss_departs_x{f}"] = first_step(cs, after_peak & (tl <= tl[peak] / f))
    return out


def plot(rows, csv, dep, keys, title, out):
    s = np.array([r["step"] for r in rows])
    keep = s > 0  # log-x: step 0 dropped
    cs = csv["step"]
    ck = cs > 0
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, facecolor=SURFACE,
                                  gridspec_kw={"height_ratios": [3, 1.4]})
    series = [
        (cs[ck], csv["train_loss"][ck], TRAIN, "train loss"),
        (cs[ck], csv["test_loss"][ck], TEST, "test loss"),
        (s[keep], np.array([r["excluded_loss"] for r in rows])[keep], EXCLUDED, "excluded loss (train)"),
        (s[keep], np.array([r["restricted_loss"] for r in rows])[keep], RESTRICTED, "restricted loss (train)"),
    ]
    ctrl = np.array([max(r["control_excluded_losses"]) for r in rows])[keep]
    ax.plot(s[keep], ctrl, color=MUTED, lw=1.5, ls="--", label="excluded loss, random non-key freqs (worst of 3)")
    for x, y, c, lab in series:
        ax.plot(x, y, color=c, lw=2, label=lab)
        ax.annotate(lab, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel("cross-entropy (float64)", color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK2)
    ax2.plot(cs[ck], csv["test_acc"][ck], color=TEST, lw=2)
    ax2.set_ylabel("test accuracy", color=INK2)
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("step (log scale)", color=INK2)
    marks = [(dep["excluded_departs_x2"], "excluded ×2"), (dep["restricted_departs_x2"], "restricted ×2"),
             (dep["test_acc_ge_0.5"], "test acc 0.5")]
    for step, lab in marks:
        if step:
            for a in (ax, ax2):
                a.axvline(step, color=MUTED, lw=1, ls="--")
            ax2.annotate(f"{lab}\n{step:,}", (step, 0.55), xytext=(4, 0), textcoords="offset points",
                         fontsize=8, color=INK2)
    for a in (ax, ax2):
        style(a)
    fig.suptitle(f"{title}: progress measures, key freqs {keys}", color=INK, fontsize=12, x=0.07, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


TABLE_STEPS = (500, 1000, 2000, 3000, 5000, 8000)


def table(rows, csv, steps=TABLE_STEPS):
    """Absolute values and ratios at the given checkpoints. Returns (header, list of row lists)."""
    by_step = {r["step"]: r for r in rows}
    acc = dict(zip(csv["step"].tolist(), csv["test_acc"].tolist()))
    header = ["step", "train_loss", "test_loss", "test_acc", "excluded_loss_train", "restricted_loss_train",
              "restricted_loss_test", "excluded/train", "control_excluded/train (worst)"]
    out = []
    for st in steps:
        r = by_step.get(st)
        if r is None:
            continue
        out.append([st, r["train_loss"], r["test_loss"], acc.get(st), r["excluded_loss"], r["restricted_loss"],
                    r["restricted_loss_test"], r["excluded_loss"] / r["train_loss"],
                    max(r["control_excluded_losses"]) / r["train_loss"]])
    return header, out


def write_table(header, rows, out_dir):
    import csv as csvmod
    with open(out_dir / "progress_table.csv", "w", newline="") as f:
        w = csvmod.writer(f)
        w.writerow(header)
        w.writerows(rows)
    fmt = lambda v: "–" if v is None else (f"{v:,}" if isinstance(v, int) else f"{v:.3g}")
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    md.append("")
    md.append("Losses are float64 cross-entropy. Excluded and restricted use one global coefficient per key "
              "frequency. Generated by `analysis/progress.py`.")
    (out_dir / "progress_table.md").write_text("\n".join(md) + "\n")
    return "\n".join(md)


def keys_from_fourier(path):
    r = json.loads(Path(path).read_text())
    return r["key_freq_agreement"]["intersection"], r["step"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--fourier_json", default="results/fourier.json")
    ap.add_argument("--key_freqs", type=int, nargs="+", default=None, help="override the key frequencies")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.key_freqs:
        keys, source = sorted(args.key_freqs), "cli"
    else:
        keys, ref = keys_from_fourier(args.fourier_json)
        source = f"intersection of embed/unembed/neuron key sets in {args.fourier_json} (step {ref})"
    assert keys, "no key frequencies"
    rows, csv, p, control_sets = progress_measures(args.run_dir, keys)
    dep = departures(rows, csv, p)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = json.loads((Path(args.run_dir) / "config.json").read_text())["name"]
    result = {"run": name, "key_freqs": keys, "key_freq_source": source, "loss_set": "train",
              "factors": list(FACTORS), "control_sets": control_sets,
              "departures": dep, "checkpoints": rows}
    (out_dir / "progress.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(rows, csv, dep, keys, name, out_dir / "progress_measures.png")
    print(write_table(*table(rows, csv), out_dir))
    print(f"key freqs {keys} ({source}); {len(rows)} checkpoints up to step {rows[-1]['step']}")
    print(json.dumps(dep, indent=2))
