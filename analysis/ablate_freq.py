"""Ablate Fourier frequencies from the token embedding W_E at one checkpoint.

Usage: python -m analysis.ablate_freq runs/main_s0 --step 40000 --fourier_json results/fourier.json \
           --out results/ablate_freq.json

For each ablation, the cos_k and sin_k components of W_E's token rows (0..p-1) are set to zero, and
train/test loss and accuracy are measured (float64 forward, final position). Ablations, all chosen
from fourier.json, not by hand:
  * none (baseline)
  * each shared key frequency (the intersection of the embed, unembed and neuron key sets), one at a time
  * each embed-only key frequency (in W_E's key set but not in the intersection)
  * control: the W_E frequency with the largest norm that is not in W_E's key set
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analysis.fourier import fourier_basis, load_model
from data import make_dataset, make_split


@torch.no_grad()
def evaluate(model, tokens, labels, train_idx, test_idx):
    L = model(tokens)[:, -1]
    out = {}
    for name, idx in (("train", train_idx), ("test", test_idx)):
        out[f"{name}_loss"] = F.cross_entropy(L[idx], labels[idx]).item()
        out[f"{name}_acc"] = (L[idx].argmax(-1) == labels[idx]).double().mean().item()
    return out


def ablate(run_dir, step, fourier_json):
    model, cfg = load_model(run_dir, step)
    p = cfg["p"]
    Fb = fourier_basis(p)
    fr = json.loads(Path(fourier_json).read_text())
    assert fr["step"] == step, f"fourier.json is for step {fr['step']}, not {step}"
    shared = fr["key_freq_agreement"]["intersection"]
    embed_keys = fr["embed"]["key_freqs"]
    embed_only = [k for k in embed_keys if k not in shared]
    norms = np.array(fr["embed"]["freq_norm"])
    control = max((k for k in range(1, len(norms) + 1) if k not in embed_keys), key=lambda k: norms[k - 1])

    tokens, labels = make_dataset(p)
    train_idx, test_idx = make_split(p, cfg["frac_train"], cfg["resolved_data_seed"])
    W_E0 = model.W_E.detach().clone()
    results = []
    plan = [("baseline", [])] + [("shared_key", [k]) for k in shared] + \
           [("embed_only_key", [k]) for k in embed_only] + [("control_non_key", [control])]
    for kind, ks in plan:
        C = Fb @ W_E0[:p]
        for k in ks:
            C[2 * k - 1] = 0
            C[2 * k] = 0
        with torch.no_grad():
            model.W_E.copy_(W_E0)
            model.W_E[:p] = Fb.T @ C
        results.append({"kind": kind, "freqs": ks,
                        "w_e_norm": float(norms[ks[0] - 1]) if ks else None,
                        **evaluate(model, tokens, labels, train_idx, test_idx)})
    return {"run": cfg["name"], "step": step, "shared_key_freqs": shared, "embed_only_key_freqs": embed_only,
            "control_freq": control, "ablations": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--fourier_json", default="results/fourier.json")
    ap.add_argument("--out", default="results/ablate_freq.json")
    a = ap.parse_args()
    r = ablate(a.run_dir, a.step, a.fourier_json)
    Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
    for x in r["ablations"]:
        print(f"{x['kind']:16s} {str(x['freqs']):6s} train {x['train_loss']:.3g}/{x['train_acc']:.4f}  "
              f"test {x['test_loss']:.3g}/{x['test_acc']:.4f}")
