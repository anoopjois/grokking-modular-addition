"""Test one hypothesis for the single-frequency ablation asymmetry (seed 0).

Hypothesis: removing frequency k from W_E leaves the k-dominated MLP neurons outputting a roughly
input-independent activation. W_U maps that into a fixed bias over outputs c, which competes with the
correct logit.

Usage: python -m analysis.ablate_bias runs/main_s0 --step 40000 --fourier_json results/fourier.json \
           --out results/ablate_bias.json

For each shared key frequency k (the intersection in fourier.json), test accuracy and loss are measured for:
  (i)   remove k from W_E (token rows), as in analysis/ablate_freq.py
  (ii)  (i), plus mean-ablate the k-dominated neurons: their '=' activations are replaced by their mean
        over all p^2 inputs in the UNABLATED model
  (iii) remove k from W_E and from W_U (the cos_k/sin_k components along the output axis c)
k-dominated neurons are neurons whose best single frequency is k with FVE >= fve_threshold, using
the same definition and threshold as fourier.json.

Premise check: under (i), the ratio (variance of the k-dominated neurons' activations over inputs) /
(variance in the unablated model), averaged over those neurons. Low values mean the activations have
become roughly input-independent.

Decision rule (fixed before running):
  gap closed by a variant = (acc_variant - acc_i) / (acc_baseline - acc_i), computed only when
  acc_baseline - acc_i >= MIN_GAP. A variant "recovers" k if it closes >= RECOVER_FRAC of the gap.
  Verdict: "supported" if (ii) or (iii) recovers every key frequency that has a gap; "partially supported"
  if it recovers some but not all; "not supported" if it recovers none.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from analysis.fourier import fourier_basis, load_model
from data import make_dataset, make_split

MIN_GAP = 0.01
RECOVER_FRAC = 0.5


@torch.no_grad()
def forward(model, tokens, neuron_idx=None, neuron_values=None):
    """Transformer.forward, optionally overriding MLP activations at the final position.
    Returns (logits at '=' [N, p], hidden at '=' [N, d_mlp])."""
    x = model.W_E[tokens] + model.W_pos[: tokens.shape[1]]
    x = x + model.attn(x)
    hidden = torch.relu(torch.einsum("md,btd->btm", model.W_in, x) + model.b_in)
    if neuron_idx is not None and len(neuron_idx):
        hidden[:, -1, neuron_idx] = neuron_values
    x = x + torch.einsum("dm,btm->btd", model.W_out, hidden) + model.b_out
    return (x @ model.W_U)[:, -1], hidden[:, -1]


def remove_freq_rows(W, Fb, k):
    """W: [p, D]; zero the cos_k/sin_k components along dim 0."""
    C = Fb @ W
    C[2 * k - 1] = 0
    C[2 * k] = 0
    return Fb.T @ C


def metrics(logits, labels, idx):
    return {"test_loss": F.cross_entropy(logits[idx], labels[idx]).item(),
            "test_acc": (logits[idx].argmax(-1) == labels[idx]).double().mean().item()}


def run(run_dir, step, fourier_json):
    model, cfg = load_model(run_dir, step)
    p = cfg["p"]
    Fb = fourier_basis(p)
    fr = json.loads(Path(fourier_json).read_text())
    assert fr["step"] == step, f"fourier.json is for step {fr['step']}, not {step}"
    keys = fr["key_freq_agreement"]["intersection"]
    n = fr["neurons"]
    best_k = torch.tensor(n["best_freq"])
    best_fve = torch.tensor(n["best_fve"])

    tokens, labels = make_dataset(p)
    _, test_idx = make_split(p, cfg["frac_train"], cfg["resolved_data_seed"])
    W_E0, W_U0 = model.W_E.detach().clone(), model.W_U.detach().clone()
    logits0, hidden0 = forward(model, tokens)
    base = metrics(logits0, labels, test_idx)
    clean_mean, clean_var = hidden0.mean(0), hidden0.var(0)

    def set_weights(W_E, W_U):
        model.W_E.copy_(W_E)
        model.W_U.copy_(W_U)

    rows = []
    for k in keys:
        idx = torch.nonzero((best_k == k) & (best_fve >= n["fve_threshold"])).flatten()
        W_E_k = W_E0.clone()
        W_E_k[:p] = remove_freq_rows(W_E0[:p], Fb, k)
        with torch.no_grad():
            set_weights(W_E_k, W_U0)
            li, hi = forward(model, tokens)
            lii, _ = forward(model, tokens, idx, clean_mean[idx].expand(len(tokens), -1))
            set_weights(W_E_k, remove_freq_rows(W_U0.T, Fb, k).T)
            liii, _ = forward(model, tokens)
            set_weights(W_E0, W_U0)
        r = {"k": k, "n_dominated_neurons": len(idx),
             "premise_var_ratio": float((hi[:, idx].var(0) / clean_var[idx]).mean()) if len(idx) else None,
             "i_we_only": metrics(li, labels, test_idx),
             "ii_we_plus_mean_ablate": metrics(lii, labels, test_idx),
             "iii_we_and_wu": metrics(liii, labels, test_idx)}
        gap = base["test_acc"] - r["i_we_only"]["test_acc"]
        r["gap"] = gap
        for v in ("ii_we_plus_mean_ablate", "iii_we_and_wu"):
            r[v]["gap_closed"] = (r[v]["test_acc"] - r["i_we_only"]["test_acc"]) / gap if gap >= MIN_GAP else None
            r[v]["recovers"] = None if gap < MIN_GAP else r[v]["gap_closed"] >= RECOVER_FRAC
        rows.append(r)

    with_gap = [r for r in rows if r["gap"] >= MIN_GAP]
    recovered = [r["k"] for r in with_gap if r["ii_we_plus_mean_ablate"]["recovers"] or r["iii_we_and_wu"]["recovers"]]
    verdict = ("supported" if with_gap and len(recovered) == len(with_gap)
               else "partially supported" if recovered else "not supported")
    return {"run": cfg["name"], "step": step, "keys": keys, "baseline": base, "min_gap": MIN_GAP,
            "recover_frac": RECOVER_FRAC, "fve_threshold": n["fve_threshold"], "per_key": rows,
            "keys_with_gap": [r["k"] for r in with_gap], "keys_recovered": recovered, "verdict": verdict}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--fourier_json", default="results/fourier.json")
    ap.add_argument("--out", default="results/ablate_bias.json")
    a = ap.parse_args()
    r = run(a.run_dir, a.step, a.fourier_json)
    Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
    print(f"baseline test acc {r['baseline']['test_acc']:.4f}")
    for x in r["per_key"]:
        g = lambda v: "–" if x[v]["gap_closed"] is None else f"{x[v]['gap_closed']:+.2f}"
        print(f"k={x['k']:2d} n={x['n_dominated_neurons']:3d} var_ratio={x['premise_var_ratio']:.3f}  "
              f"(i) {x['i_we_only']['test_acc']:.4f}  (ii) {x['ii_we_plus_mean_ablate']['test_acc']:.4f} [{g('ii_we_plus_mean_ablate')}]"
              f"  (iii) {x['iii_we_and_wu']['test_acc']:.4f} [{g('iii_we_and_wu')}]")
    print("verdict:", r["verdict"], "recovered:", r["keys_recovered"], "of", r["keys_with_gap"])
