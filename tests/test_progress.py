import math

import numpy as np
import torch

from analysis.progress import departures, key_freq_directions, split_logits

P = 113


def test_directions_orthogonal():
    D = key_freq_directions(P, [3, 5, 23])
    G = torch.einsum("knc,jnc->kj", D, D)
    assert torch.allclose(G, torch.diag(torch.diag(G)), atol=1e-6)
    assert torch.allclose(torch.diag(G), torch.full((3,), P ** 3 / 2, dtype=torch.float64))


def test_split_logits_recovers_planted_components():
    torch.manual_seed(0)
    D = key_freq_directions(P, [3, 5, 23])
    other = key_freq_directions(P, [7])[0]
    L = 2.0 * D[0] - 0.5 * D[2] + 3.0 * other
    restricted, excluded = split_logits(L, D)
    assert torch.allclose(restricted, 2.0 * D[0] - 0.5 * D[2], atol=1e-9)
    assert torch.allclose(excluded, 3.0 * other, atol=1e-9)


def test_projection_is_global_not_per_pair():
    # amplitude of d_3 varies across (a, b) rows; a global fit returns the mean amplitude everywhere,
    # whereas a per-(a, b) projection would reproduce L exactly.
    D = key_freq_directions(P, [3])
    amp = torch.linspace(0.0, 2.0, P * P, dtype=torch.float64)[:, None]
    L = amp * D[0]
    restricted, excluded = split_logits(L, D)
    expected_coeff = (L * D[0]).sum() / (D[0] ** 2).sum()
    assert torch.allclose(restricted, expected_coeff * D[0], atol=1e-9)
    assert not torch.allclose(restricted, L, atol=1e-3)


def test_departures_rules():
    # control excluded loss sits at 1.2x train loss throughout
    rows = [{"step": s, "train_loss": 1e-3, "excluded_loss": ex, "restricted_loss": rs,
             "control_excluded_losses": [1.0e-3, 1.2e-3]}
            for s, ex, rs in [(0, 1e-3, 4.7), (100, 2e-3, 4.0), (200, 3e-3, 2.0), (300, 2e-2, 0.3)]]
    csv = {"step": np.array([0, 100, 200, 300]), "test_loss": np.array([5.0, 20.0, 15.0, 1.0]),
           "test_acc": np.array([0.0, 0.05, 0.2, 0.9])}
    d = departures(rows, csv, P)
    assert d["excluded_raw_departs_x2"] == 100  # raw rule: 2e-3 >= 2 * 1e-3
    assert d["excluded_departs_x2"] == 200      # control-relative: 2.0 < 2.4, 3.0 >= 2.4
    assert d["excluded_departs_x10"] == 300     # 20 >= 12
    assert math.isclose(d["max_control_ratio"], 1.2)
    assert d["excluded_loss_min_step"] == 0
    assert d["restricted_departs_x2"] == 200  # 2.0 <= ln(113)/2 = 2.36
    assert d["restricted_departs_x10"] == 300  # 0.3 <= 0.47
    assert d["test_loss_peak_step"] == 100 and d["test_loss_departs_x2"] == 300
    assert d["test_acc_ge_0.1"] == 200 and d["test_acc_ge_0.5"] == 300
    assert math.isclose(math.log(P) / 2, 2.3637, rel_tol=1e-3)
