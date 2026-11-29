"""Fourier analysis of a trained run (Nanda et al. 2023, sec. 4-5).

Usage:
    python -m analysis.fourier runs/main_s0                 # latest checkpoint, writes results/
    python -m analysis.fourier runs/main_s0 --step 40000 --out_dir results

Outputs (in --out_dir): fourier.json, fourier_spectra.png, fourier_neuron_fve.png, fourier_gini.png

Conventions
-----------
* Basis: rows of F (shape [p, p]) are the constant 1/sqrt(p), then for k = 1..(p-1)/2
  sqrt(2/p) cos(2 pi k x / p) and sqrt(2/p) sin(2 pi k x / p). F is orthonormal, so squared
  norms ("energy") are additive across basis vectors and sum to the squared Frobenius norm.
* Frequency norm of a weight matrix: sqrt(energy in cos_k + energy in sin_k).
* Key frequencies (same rule for embed, unembed and neurons): sort the per-frequency energies
  in descending order and cut at the largest ratio between consecutive sorted energies, with the
  cut restricted to the top half of frequencies (at most 28 of 56). The rule has no free
  threshold. A small `gap_ratio` (about 1) means there is no sparse structure, so the chosen
  "key" set is arbitrary. That is expected before grokking; read the set together with gap_ratio.
* Neuron variance explained by frequency k: energy of that neuron's 2D Fourier transform
  (over a, b) in the 8 components built only from {1, cos_k, sin_k} x {1, cos_k, sin_k},
  excluding constant x constant, divided by the total non-constant energy (= variance x p^2).
"""
import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis.plot_curves import INK, INK2, MUTED, SURFACE, TEST, TRAIN, style
from data import make_dataset
from metrics import read_metrics
from model import Transformer

NEURON_FVE_THRESHOLD = 0.85  # a neuron is "dominated" by one frequency if it explains >= this share
GINI_EVERY = 1000


# ---------- basis and per-frequency norms ----------

def fourier_basis(p):
    """[p, p] orthonormal real Fourier basis; row 0 constant, rows 2k-1 / 2k = cos_k / sin_k."""
    assert p % 2 == 1, "basis layout assumes odd p"
    x = torch.arange(p, dtype=torch.float64)
    rows = [torch.ones(p, dtype=torch.float64) / math.sqrt(p)]
    for k in range(1, (p - 1) // 2 + 1):
        rows.append(torch.cos(2 * math.pi * k * x / p) * math.sqrt(2 / p))
        rows.append(torch.sin(2 * math.pi * k * x / p) * math.sqrt(2 / p))
    F = torch.stack(rows)
    assert torch.allclose(F @ F.T, torch.eye(p, dtype=torch.float64), atol=1e-10), "basis not orthonormal"
    return F


def freq_energy(coeffs):
    """coeffs: [p, ...] in the basis along dim 0. Returns (const_energy, energy[k-1] for k = 1..K)."""
    e = (coeffs ** 2).reshape(coeffs.shape[0], -1).sum(dim=1)
    return e[0].item(), (e[1::2] + e[2::2]).numpy()


def key_frequencies(energy):
    """Largest-gap rule on sorted energies (cut within the top half). Returns (sorted list of k, gap_ratio)."""
    order = np.argsort(energy)[::-1]
    srt = energy[order]
    max_cut = len(energy) // 2
    ratios = srt[:max_cut] / np.maximum(srt[1:max_cut + 1], 1e-300)
    c = int(np.argmax(ratios)) + 1  # keep the top c frequencies
    return sorted(int(k) + 1 for k in order[:c]), float(ratios[c - 1])


def gini(x):
    """Gini coefficient of non-negative values (0 = uniform, (n-1)/n = all mass on one)."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    return float((2 * np.sum(np.arange(1, n + 1) * x)) / (n * x.sum()) - (n + 1) / n)


def component_report(const_e, energy, total_e):
    keys, gap = key_frequencies(energy)
    return {
        "freq_norm": np.sqrt(energy).tolist(),  # index k-1
        "const_norm": math.sqrt(const_e),
        "key_freqs": keys,
        "gap_ratio": gap,
        "key_energy_fraction": float(energy[[k - 1 for k in keys]].sum() / total_e),
        "uniform_baseline_fraction": len(keys) / len(energy),  # what the key set would carry if energy were flat
        "gini": gini(np.sqrt(energy)),
    }


# ---------- model access ----------

def load_model(run_dir, step):
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    model = Transformer(cfg["p"], cfg["d_model"], cfg["n_heads"], cfg["d_head"], cfg["d_mlp"]).double()
    ckpt = torch.load(Path(run_dir) / "checkpoints" / f"step_{step:06d}.pt", map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    return model.eval(), cfg


def available_steps(run_dir):
    pat = re.compile(r"step_(\d{6})\.pt$")
    return sorted(int(m.group(1)) for f in (Path(run_dir) / "checkpoints").iterdir() if (m := pat.match(f.name)))


@torch.no_grad()
def mlp_hidden_at_eq(model, tokens):
    """ReLU MLP activations at the final ('=') position: [N, d_mlp]. Mirrors Transformer.forward."""
    x = model.W_E[tokens] + model.W_pos[: tokens.shape[1]]
    x = x + model.attn(x)
    hidden = torch.relu(torch.einsum("md,btd->btm", model.W_in, x) + model.b_in)
    # sanity check: completing the forward pass from here reproduces the model's logits
    out = (x + torch.einsum("dm,btm->btd", model.W_out, hidden) + model.b_out) @ model.W_U
    assert torch.allclose(out, model(tokens)), "mlp_hidden_at_eq diverged from Transformer.forward"
    return hidden[:, -1]


def neuron_freq_fve(hidden, F, p):
    """hidden: [p*p, M] ordered (a, b) as in make_dataset. Returns fve [M, K] and per-neuron var energy [M]."""
    H = hidden.reshape(p, p, -1)                       # [a, b, M]
    C = torch.einsum("ia,jb,abm->ijm", F, F, H)        # 2D Fourier coefficients
    E = C ** 2
    total = E.sum(dim=(0, 1)) - E[0, 0]                # non-constant energy per neuron
    K = (p - 1) // 2
    fve = torch.zeros(H.shape[2], K, dtype=torch.float64)
    for k in range(1, K + 1):
        idx = [0, 2 * k - 1, 2 * k]
        fve[:, k - 1] = E[idx][:, idx].sum(dim=(0, 1)) - E[0, 0]
    return fve / total.clamp_min(1e-300).unsqueeze(1), total, E


# ---------- main analysis ----------

def analyse(run_dir, step, out_dir):
    torch.set_num_threads(1)  # stay light while a training run shares the CPU
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg = load_model(run_dir, step)
    p = cfg["p"]
    F = fourier_basis(p)

    W_E = model.W_E.detach()[:p]                       # rows for tokens 0..p-1 (drop '=')
    W_U = model.W_U.detach()                           # [D, p]
    embed = component_report(*freq_energy(F @ W_E), (W_E ** 2).sum().item())
    unembed = component_report(*freq_energy(F @ W_U.T), (W_U ** 2).sum().item())

    tokens, _ = make_dataset(p)
    hidden = mlp_hidden_at_eq(model, tokens)
    fve, var_energy, E = neuron_freq_fve(hidden, F, p)
    alive = var_energy > 1e-12
    best_k = fve.argmax(dim=1) + 1
    best_fve = fve.max(dim=1).values
    # aggregate neuron energy per frequency (same 8-component definition, summed over live neurons)
    neuron_energy = (fve[alive] * var_energy[alive].unsqueeze(1)).sum(dim=0).numpy()
    neuron_keys, neuron_gap = key_frequencies(neuron_energy)
    dominated = alive & (best_fve >= NEURON_FVE_THRESHOLD)
    dom_by_key = dominated & torch.isin(best_k, torch.tensor(neuron_keys))
    n_alive = int(alive.sum())
    neurons = {
        "n_neurons": int(hidden.shape[1]),
        "n_dead": int((~alive).sum()),
        "fve_threshold": NEURON_FVE_THRESHOLD,
        "best_freq": best_k.tolist(),
        "best_fve": best_fve.tolist(),
        "aggregate_freq_energy": neuron_energy.tolist(),
        "key_freqs": neuron_keys,
        "gap_ratio": neuron_gap,
        "frac_dominated_by_single_freq": int(dominated.sum()) / n_alive,
        "frac_dominated_by_key_freq": int(dom_by_key.sum()) / n_alive,
        "median_best_fve": float(best_fve[alive].median()),
        "neurons_per_key_freq": {k: int((dominated & (best_k == k)).sum()) for k in neuron_keys},
    }

    sets = {"embed": set(embed["key_freqs"]), "unembed": set(unembed["key_freqs"]), "neurons": set(neuron_keys)}
    union = set.union(*sets.values())
    agreement = {
        "all_equal": len({frozenset(s) for s in sets.values()}) == 1,
        "intersection": sorted(set.intersection(*sets.values())),
        "union": sorted(union),
        "jaccard": len(set.intersection(*sets.values())) / len(union),
        "only_in": {name: sorted(s - set.union(*(t for n, t in sets.items() if n != name)))
                    for name, s in sets.items()},
    }

    gini_traj = gini_trajectory(run_dir, p, F)
    result = {
        "run": cfg["name"], "step": step, "p": p,
        "basis": "orthonormal real Fourier: const, sqrt(2/p)cos, sqrt(2/p)sin, k=1..(p-1)/2",
        "key_freq_rule": "largest ratio between consecutive sorted per-frequency energies, cut in top half",
        "embed": embed, "unembed": unembed, "neurons": neurons,
        "key_freq_agreement": agreement,
        "gini_trajectory": gini_traj,
    }
    (out_dir / "fourier.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_norms(result, out_dir / "fourier_spectra.png")
    plot_fve(result, out_dir / "fourier_neuron_fve.png")
    plot_gini(result, out_dir / "fourier_gini.png")
    return result


def gini_trajectory(run_dir, p, F):
    """Gini of W_E's per-frequency norms at every GINI_EVERY steps that has a checkpoint, plus test_acc."""
    m = read_metrics(run_dir / "metrics.csv")
    acc_at = dict(zip(m["step"].tolist(), m["test_acc"].tolist()))
    traj = []
    for s in available_steps(run_dir):
        if s % GINI_EVERY:
            continue
        ckpt = torch.load(run_dir / "checkpoints" / f"step_{s:06d}.pt", map_location="cpu")
        W_E = ckpt["model_state"]["W_E"].double()[:p]
        _, e = freq_energy(F @ W_E)
        traj.append({"step": s, "gini": gini(np.sqrt(e)), "test_acc": acc_at.get(s)})
    return traj


# ---------- plots (same light style as plot_curves) ----------

def _bars(ax, norms, keys, title):
    k = np.arange(1, len(norms) + 1)
    colors = [TRAIN if i in keys else MUTED for i in k]
    ax.bar(k, norms, color=colors, width=0.8)
    for i in keys:
        ax.annotate(str(i), (i, norms[i - 1]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK2)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylabel("norm (cos + sin)", color=INK2)
    style(ax)


def plot_norms(r, out):
    """Three spectra: W_E and W_U per-frequency norms, and the MLP neurons' aggregate energy share."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, facecolor=SURFACE)
    for ax, key, name in ((axes[0], "embed", "W_E"), (axes[1], "unembed", "W_U")):
        c = r[key]
        _bars(ax, c["freq_norm"], c["key_freqs"],
              f"{name}: key freqs {c['key_freqs']} carry {100 * c['key_energy_fraction']:.1f}% of energy "
              f"(gap ratio {c['gap_ratio']:.2f})")
    n = r["neurons"]
    e = np.array(n["aggregate_freq_energy"])
    _bars(axes[2], (100 * e / e.sum()).tolist(), n["key_freqs"],
          f"MLP neurons at '=': key freqs {n['key_freqs']} (gap ratio {n['gap_ratio']:.2f})")
    axes[2].set_ylabel("% of neuron variance", color=INK2)
    axes[2].set_xlabel("frequency k", color=INK2)
    fig.suptitle(f"{r['run']} step {r['step']:,}: Fourier spectra (blue = key)",
                 color=INK, fontsize=12, x=0.07, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_fve(r, out):
    n = r["neurons"]
    fve = np.array(n["best_fve"])
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    ax.hist(fve, bins=np.linspace(0, 1, 41), color=TRAIN, edgecolor=SURFACE, linewidth=1)
    ax.axvline(n["fve_threshold"], color=MUTED, ls="--", lw=1)
    ax.annotate(f"threshold {n['fve_threshold']}\n{100 * n['frac_dominated_by_key_freq']:.1f}% of live neurons\n"
                f"dominated by a key freq", (n["fve_threshold"], ax.get_ylim()[1] * 0.85),
                xytext=(-6, 0), textcoords="offset points", ha="right", fontsize=9, color=INK2)
    ax.set_xlabel("fraction of neuron variance explained by its best single frequency", color=INK2)
    ax.set_ylabel("neurons", color=INK2)
    ax.set_title(f"{r['run']} step {r['step']:,}: MLP neurons at '=' ({n['n_dead']} dead excluded from %)",
                 loc="left", fontsize=11, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_gini(r, out):
    t = r["gini_trajectory"]
    s = [d["step"] for d in t]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, facecolor=SURFACE)
    a1.plot(s, [d["gini"] for d in t], color=TRAIN, lw=2, marker="o", ms=4)
    a1.set_ylabel("Gini of W_E freq norms", color=INK2)
    a2.plot(s, [d["test_acc"] for d in t], color=TEST, lw=2, marker="o", ms=4)
    a2.set_ylabel("test accuracy", color=INK2)
    a2.set_ylim(-0.02, 1.02)
    a2.set_xlabel("step", color=INK2)
    for ax in (a1, a2):
        style(ax)
    fig.suptitle(f"{r['run']}: embedding frequency sparsity vs generalisation (every {GINI_EVERY} steps)",
                 color=INK, fontsize=12, x=0.07, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest available)")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    step = args.step if args.step is not None else available_steps(args.run_dir)[-1]
    r = analyse(args.run_dir, step, args.out_dir)
    print(f"step {r['step']}")
    for name in ("embed", "unembed"):
        c = r[name]
        print(f"{name:8s} key {c['key_freqs']}  energy {c['key_energy_fraction']:.3f}  "
              f"(flat would be {c['uniform_baseline_fraction']:.3f})  gap {c['gap_ratio']:.2f}  gini {c['gini']:.3f}")
    n = r["neurons"]
    print(f"neurons  key {n['key_freqs']}  gap {n['gap_ratio']:.2f}  dominated(single) "
          f"{n['frac_dominated_by_single_freq']:.3f}  dominated(key) {n['frac_dominated_by_key_freq']:.3f}  "
          f"median best FVE {n['median_best_fve']:.3f}  dead {n['n_dead']}")
    a = r["key_freq_agreement"]
    print(f"agreement: all_equal={a['all_equal']} intersection={a['intersection']} only_in={a['only_in']}")
