"""1-layer transformer, no LayerNorm. Follows Nanda et al. 2023 (init and biases from their code).

Shapes: B = batch, T = 3 positions, D = d_model, H = heads, K = d_head, M = d_mlp.
"""
import math

import torch
import torch.nn as nn


class Transformer(nn.Module):
    def __init__(self, p=113, d_model=128, n_heads=4, d_head=32, d_mlp=512, n_ctx=3):
        super().__init__()
        D, H, K, M = d_model, n_heads, d_head, d_mlp
        d_vocab_in, d_vocab_out = p + 1, p  # input includes '=' (id p); output only residues
        self.d_head = K
        # Embeddings
        self.W_E = nn.Parameter(torch.randn(d_vocab_in, D) / math.sqrt(D))
        self.W_pos = nn.Parameter(torch.randn(n_ctx, D) / math.sqrt(D))
        # Attention (no biases): per-head Q, K, V maps D -> K, output map H*K -> D
        self.W_Q = nn.Parameter(torch.randn(H, K, D) / math.sqrt(D))
        self.W_K = nn.Parameter(torch.randn(H, K, D) / math.sqrt(D))
        self.W_V = nn.Parameter(torch.randn(H, K, D) / math.sqrt(D))
        self.W_O = nn.Parameter(torch.randn(D, H * K) / math.sqrt(D))
        # MLP (with biases)
        self.W_in = nn.Parameter(torch.randn(M, D) / math.sqrt(D))
        self.b_in = nn.Parameter(torch.zeros(M))
        self.W_out = nn.Parameter(torch.randn(D, M) / math.sqrt(D))
        self.b_out = nn.Parameter(torch.zeros(D))
        # Unembed (no bias)
        self.W_U = nn.Parameter(torch.randn(D, d_vocab_out) / math.sqrt(d_vocab_out))
        # Causal mask: position i may attend to positions j <= i
        self.register_buffer("mask", torch.tril(torch.ones(n_ctx, n_ctx, dtype=torch.bool)))

    def attn(self, x):  # x: [B, T, D]
        q = torch.einsum("hkd,btd->bhtk", self.W_Q, x)
        k = torch.einsum("hkd,btd->bhtk", self.W_K, x)
        v = torch.einsum("hkd,btd->bhtk", self.W_V, x)
        scores = torch.einsum("bhqk,bhsk->bhqs", q, k) / math.sqrt(self.d_head)
        T = x.shape[1]
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        pattern = scores.softmax(dim=-1)                       # [B, H, Tq, Ts]
        z = torch.einsum("bhqs,bhsk->bqhk", pattern, v)        # [B, T, H, K]
        z = z.reshape(z.shape[0], z.shape[1], -1)              # [B, T, H*K], heads concatenated
        return torch.einsum("dz,btz->btd", self.W_O, z)

    def mlp(self, x):  # x: [B, T, D]
        hidden = torch.relu(torch.einsum("md,btd->btm", self.W_in, x) + self.b_in)
        return torch.einsum("dm,btm->btd", self.W_out, hidden) + self.b_out

    def forward(self, tokens):  # tokens: [B, T] long -> logits [B, T, p]
        x = self.W_E[tokens] + self.W_pos[: tokens.shape[1]]
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x @ self.W_U
