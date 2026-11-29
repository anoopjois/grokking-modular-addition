import math

import numpy as np
import torch

from analysis.fourier import fourier_basis, freq_energy, gini, key_frequencies, neuron_freq_fve

P = 113


def test_basis_orthonormal_and_layout():
    F = fourier_basis(P)
    assert F.shape == (P, P)
    assert torch.allclose(F @ F.T, torch.eye(P, dtype=torch.float64), atol=1e-10)
    x = torch.arange(P, dtype=torch.float64)
    assert torch.allclose(F[2 * 7 - 1], torch.cos(2 * math.pi * 7 * x / P) * math.sqrt(2 / P))
    assert torch.allclose(F[2 * 7], torch.sin(2 * math.pi * 7 * x / P) * math.sqrt(2 / P))


def test_synthetic_embedding_recovers_planted_freqs():
    torch.manual_seed(0)
    x = torch.arange(P, dtype=torch.float64)
    cols = []
    for k in (5, 17, 41):
        w = 2 * math.pi * k * x / P
        cols += [torch.cos(w), torch.sin(w)]
    W = torch.stack(cols, 1) @ torch.randn(6, 32, dtype=torch.float64)
    W = W + 0.01 * torch.randn(P, 32, dtype=torch.float64)
    _, e = freq_energy(fourier_basis(P) @ W)
    keys, gap = key_frequencies(e)
    assert keys == [5, 17, 41] and gap > 100


def test_key_rule_on_flat_energy_has_small_gap():
    rng = np.random.default_rng(0)
    _, gap = key_frequencies(rng.uniform(0.9, 1.1, size=56))
    assert gap < 1.2


def test_neuron_fve_single_frequency():
    a = torch.arange(P, dtype=torch.float64).repeat_interleave(P)
    b = torch.arange(P, dtype=torch.float64).repeat(P)
    w = 2 * math.pi * 9 / P
    h = torch.stack([torch.cos(w * (a + b)), torch.cos(w * a) + 0.5], 1)  # both pure frequency 9
    fve, total, _ = neuron_freq_fve(h, fourier_basis(P), P)
    assert torch.allclose(fve[:, 8], torch.ones(2, dtype=torch.float64))
    assert (fve.argmax(1) == 8).all()


def test_gini_extremes():
    assert abs(gini(np.ones(56))) < 1e-12
    assert abs(gini(np.eye(56)[0]) - 55 / 56) < 1e-12


def test_ablate_bias_forward_matches_model_and_overrides():
    from analysis.ablate_bias import forward
    from data import make_dataset
    from model import Transformer
    torch.manual_seed(0)
    m = Transformer().double().eval()
    tok, _ = make_dataset(P)
    tok = tok[:50]
    logits, hidden = forward(m, tok)
    assert torch.allclose(logits, m(tok)[:, -1])
    idx = torch.tensor([0, 5])
    vals = torch.full((50, 2), 3.0, dtype=torch.float64)
    _, h2 = forward(m, tok, idx, vals)
    assert torch.equal(h2[:, idx], vals) and torch.equal(h2[:, 1], hidden[:, 1])
