"""Transformer velocity field for flow matching from control cells to perturbed cells.

A cell is split into tokens, the tokens pass through DiT-style blocks (self-attention among cell
tokens, cross-attention to perturbation tokens, adaLN conditioning on time and perturbation), and
the tokens are read back out as a velocity over genes.

The tokenizer sets K, the number of cell tokens:
    "gene"    K = n_genes: one token per gene (gene-identity embedding + embedded expression value)
    "latent"  K = n_latent_tokens: a learned linear map from genes to K tokens (K=1 is an MLP-like model)

The drift sets a fixed term added to the network's output, v(x, t | p) = d(p) + f(x, t, p):
    "none"    d = 0: the network predicts the whole velocity (the plain flow)
    "ridge"   d(p) = a ridge prediction of knockdown p's mean change, so the network learns only the
              correction to it and the spread of the cells (see baselines.cross_fitted_ridge)

cond_dropout (default 0 = off) is the probability, in training only, that a cell's knockdown
conditioning (h and the context tokens) is swapped for a learned null. The drift is never dropped.

drift_cond (default "none") gives the network the predicted strength of the knockdown, log |d(p)|, the
norm of its ridge drift, through a small MLP added to the conditioning. It is never dropped, so the
shared (null) field can scale the cell-level change to the knockdown's strength instead of applying
one size to all. A training knockdown's drift row is out-of-fold, so the strength it sees is as noisy
as a held-out knockdown's; and one scalar cannot key a memorised response to one knockdown.

cond_scale (attribute, default 1, inference only) blends the conditional velocity toward the learned
null, v_null + s * (v_cond - v_null), as in classifier-free guidance; s < 1 shrinks the
knockdown-specific correction. evaluate.py sets it with --cond-scale.

cond_noise (default 0 = off) is the standard deviation of Gaussian noise added, in training only,
to each cell's layer-normalised knockdown embedding. It blurs the exact embedding, so the network
cannot key a memorised response to one training knockdown, only to a neighbourhood of embeddings.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    args = 1000 * t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        context = x if context is None else context
        B, N, D = x.shape
        M, h = context.shape[1], self.heads
        q = self.q(x).view(B, N, h, D // h).transpose(1, 2)
        k, v = self.kv(context).view(B, M, 2, h, D // h).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross_attn = Attention(dim, heads)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = self.ada(cond).chunk(9, dim=-1)
        x = x + g1[:, None] * self.self_attn(modulate(self.norm1(x), b1, s1))
        x = x + g2[:, None] * self.cross_attn(modulate(self.norm2(x), b2, s2), context)
        return x + g3[:, None] * self.mlp(modulate(self.norm3(x), b3, s3))


class PerturbationEncoder(nn.Module):
    """Maps a perturbation to a conditioning vector and `n_tokens` context tokens. With a table of
    pretrained embeddings (e.g. ESM2) it can encode perturbations never seen in training; without
    one it learns a free embedding per perturbation (the one-hot ablation)."""

    def __init__(self, n_perts: int, dim: int, n_tokens: int, table: np.ndarray | None, noise: float = 0.0):
        super().__init__()
        self.n_tokens, self.noise = n_tokens, noise
        if table is None:
            self.table = None
            self.embed = nn.Embedding(n_perts, dim)
            in_dim = dim
        else:
            self.register_buffer("table", torch.as_tensor(table, dtype=torch.float32), persistent=False)
            in_dim = table.shape[1]
        self.norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(nn.Linear(in_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.to_tokens = nn.Linear(dim, n_tokens * dim)

    def forward(self, pert: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.embed(pert) if self.table is None else self.table[pert]
        z = self.norm(raw)
        if self.training and self.noise > 0:
            z = z + self.noise * torch.randn_like(z)
        h = self.mlp(z)
        return h, self.to_tokens(h).view(len(pert), self.n_tokens, -1)


class VelocityField(nn.Module):
    def __init__(self, n_genes: int, n_perts: int, pert_table: np.ndarray | None = None, *,
                 tokenizer: str = "gene", n_latent_tokens: int = 64, dim: int = 256, depth: int = 6,
                 heads: int = 8, n_pert_tokens: int = 4, mlp_ratio: float = 4.0,
                 grad_checkpoint: bool = False, drift: str = "none", drift_table: np.ndarray | None = None,
                 cond_dropout: float = 0.0, cond_noise: float = 0.0, drift_cond: str = "none"):
        super().__init__()
        if tokenizer not in ("gene", "latent"):
            raise ValueError(f"unknown tokenizer {tokenizer!r}")
        if drift not in ("none", "ridge"):
            raise ValueError(f"unknown drift {drift!r}")
        if drift_cond not in ("none", "norm") or (drift_cond != "none" and drift != "ridge"):
            raise ValueError(f"drift_cond {drift_cond!r} needs drift: ridge")
        self.tokenizer, self.n_genes, self.dim = tokenizer, n_genes, dim
        self.grad_checkpoint = grad_checkpoint

        if tokenizer == "gene":
            self.gene_embed = nn.Parameter(0.02 * torch.randn(n_genes, dim))
            self.value_embed = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.target_embed = nn.Parameter(0.02 * torch.randn(dim))
            self.head = nn.Linear(dim, 1)
        else:
            self.n_tokens = n_latent_tokens
            self.in_proj = nn.Linear(n_genes, n_latent_tokens * dim)
            self.pos_embed = nn.Parameter(0.02 * torch.randn(n_latent_tokens, dim))
            self.head = nn.Linear(n_latent_tokens * dim, n_genes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.pert_encoder = PerturbationEncoder(n_perts, dim, n_pert_tokens, pert_table, cond_noise)
        self.cond_dropout = cond_dropout
        self.cond_scale = 1.0  # inference only; needs the null from cond_dropout to be anything else
        if cond_dropout > 0:
            self.null_h = nn.Parameter(torch.zeros(dim))
            self.null_context = nn.Parameter(0.02 * torch.randn(n_pert_tokens, dim))
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.drift_mlp = None
        if drift_cond == "norm":
            self.drift_mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.drift_mlp[-1].weight)
            nn.init.zeros_(self.drift_mlp[-1].bias)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)

        # Persistent, so checkpoints carry the table; without a table (evaluate.py) it is zeros
        # until load_state_dict fills it.
        table = None
        if drift == "ridge":
            table = torch.zeros(n_perts, n_genes) if drift_table is None else torch.as_tensor(drift_table).float()
            if table.shape != (n_perts, n_genes):
                raise ValueError(f"drift table is {tuple(table.shape)}, expected {(n_perts, n_genes)}")
        self.register_buffer("drift", table)

    def tokenize(self, x: torch.Tensor, target: torch.Tensor | None) -> torch.Tensor:
        if self.tokenizer == "latent":
            return self.in_proj(x).view(len(x), self.n_tokens, self.dim) + self.pos_embed
        tokens = self.gene_embed + self.value_embed(x[..., None])
        if target is not None:
            # Mark the knocked-down gene's own token, when that gene is among the measured genes.
            # Written into one token per cell, rather than adding a mask the size of every token.
            rows = torch.arange(len(x), device=x.device)
            mark = (target >= 0).to(tokens.dtype)[:, None] * self.target_embed
            tokens.index_put_((rows, target.clamp_min(0)), mark, accumulate=True)
        return tokens

    def detokenize(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.tokenizer == "latent":
            return self.head(tokens.flatten(1))
        return self.head(tokens).squeeze(-1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, pert: torch.Tensor,
                target: torch.Tensor | None = None) -> torch.Tensor:
        h, context = self.pert_encoder(pert)
        if self.training and self.cond_dropout > 0:
            drop = torch.rand(len(pert), device=h.device) < self.cond_dropout
            h = torch.where(drop[:, None], self.null_h, h)
            context = torch.where(drop[:, None, None], self.null_context, context)
        base = self.time_mlp(timestep_embedding(t, self.dim))
        if self.drift_mlp is not None:
            base = base + self.drift_mlp(torch.log(self.drift[pert].norm(dim=-1, keepdim=True) + 1e-3))
        v = self._field(x, base, h, context, target)
        if not self.training and self.cond_scale != 1.0:
            # Blend toward the learned null: v_null + s * (v_cond - v_null). s = 0 drops the
            # knockdown conditioning and keeps only the drift and the shared, unconditioned field.
            null_h = self.null_h.expand_as(h)
            null_context = self.null_context.expand_as(context)
            v_null = self._field(x, base, null_h, null_context, target)
            v = v_null + self.cond_scale * (v - v_null)
        return v if self.drift is None else v + self.drift[pert]

    def _field(self, x: torch.Tensor, base: torch.Tensor, h: torch.Tensor, context: torch.Tensor,
               target: torch.Tensor | None) -> torch.Tensor:
        """The network's output, given `base` (time, plus strength with drift_cond) and the knockdown
        conditioning h and context."""
        cond = base + h
        tokens = self.tokenize(x, target)
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                tokens = checkpoint(block, tokens, cond, context, use_reentrant=False)
            else:
                tokens = block(tokens, cond, context)
        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        return self.detokenize(modulate(self.final_norm(tokens), shift, scale))


def build_model(cfg: dict, n_genes: int, n_perts: int, pert_table: np.ndarray | None,
                drift_table: np.ndarray | None = None) -> VelocityField:
    cfg = dict(cfg)
    if cfg.pop("pert_encoding", "esm") == "onehot":
        pert_table = None
    return VelocityField(n_genes, n_perts, pert_table, drift_table=drift_table, **cfg)
