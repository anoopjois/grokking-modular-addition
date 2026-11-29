import torch

from data import make_dataset
from model import Transformer

P = 113


def test_forward_shape():
    m = Transformer(p=P)
    x, _ = make_dataset(P)
    assert m(x[:7]).shape == (7, 3, P)


def test_param_count():
    m = Transformer(p=P)
    expected = (
        (P + 1) * 128 + 3 * 128          # W_E, W_pos
        + 3 * 4 * 32 * 128 + 128 * 128   # W_Q, W_K, W_V, W_O
        + 512 * 128 + 512 + 128 * 512 + 128  # MLP
        + 128 * P                        # W_U
    )
    assert sum(p.numel() for p in m.parameters()) == expected == 226688


def test_no_layernorm():
    m = Transformer(p=P)
    assert not any(isinstance(mod, torch.nn.LayerNorm) for mod in m.modules())


def test_causal_final_position_only_depends_on_inputs_not_future():
    # Changing token at position 2 must not change outputs at positions 0, 1.
    torch.manual_seed(0)
    m = Transformer(p=P)
    x = torch.tensor([[3, 5, P]])
    x2 = torch.tensor([[3, 5, 7]])
    out, out2 = m(x), m(x2)
    assert torch.allclose(out[:, :2], out2[:, :2])
    assert not torch.allclose(out[:, 2], out2[:, 2])
