"""Dataset for (a + b) mod p with input sequence [a, b, =]."""
import torch


def make_dataset(p: int):
    """All p^2 pairs in (a, b) order. inputs: [p^2, 3] long, labels: [p^2] long.
    The '=' token has id p."""
    a = torch.arange(p).repeat_interleave(p)  # 0,0,...,0,1,1,...
    b = torch.arange(p).repeat(p)             # 0,1,...,p-1,0,1,...
    eq = torch.full_like(a, p)
    inputs = torch.stack([a, b, eq], dim=1)
    labels = (a + b) % p
    return inputs, labels


def make_split(p: int, frac_train: float, seed: int):
    """Random split of the p^2 indices. Only `seed` decides it, through a local generator,
    so the split does not depend on global RNG state."""
    n = p * p
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_train = int(frac_train * n)
    return perm[:n_train], perm[n_train:]
