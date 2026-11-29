import torch

from data import make_dataset, make_split

P = 113


def test_dataset_shapes_and_labels():
    x, y = make_dataset(P)
    assert x.shape == (P * P, 3) and y.shape == (P * P,)
    assert (x[:, 2] == P).all()
    assert ((x[:, 0] + x[:, 1]) % P == y).all()
    # every pair appears exactly once
    assert len(set(map(tuple, x[:, :2].tolist()))) == P * P


def test_split_sizes_disjoint_cover():
    tr, te = make_split(P, 0.3, seed=0)
    assert len(tr) == int(0.3 * P * P) == 3830
    assert len(te) == P * P - 3830
    s_tr, s_te = set(tr.tolist()), set(te.tolist())
    assert not (s_tr & s_te)
    assert s_tr | s_te == set(range(P * P))


def test_split_deterministic_and_seed_dependent():
    a1, _ = make_split(P, 0.3, seed=0)
    torch.manual_seed(12345)  # global RNG must not matter
    a2, _ = make_split(P, 0.3, seed=0)
    b, _ = make_split(P, 0.3, seed=1)
    assert torch.equal(a1, a2)
    assert not torch.equal(a1, b)
