"""IndexerHead: query, key, and head-weight projections (stage 1).

Phase: M3-S10-T1.
Contract: docs/01-architecture-and-repository.md#crindexerhead-m3-provisional-in-m2
and docs/05-reference-numbers.md (§1, §7): ~2.3M parameters with defaults
(query 2.1M, key 0.13M, weights 0.02M).

Structure: RMSNorm on hidden state (1024), then:

* ``W_q``: 1024 -> H_I * d_I (16 x 128), one query per indexer head;
* ``W_k``: 1024 -> d_I (128), ONE key per token (shared across heads);
* ``W_w``: 1024 -> H_I (16), weight for each head.

Score of a context token ``s`` for a question with tokens ``t``::

    score[s] = sum_t sum_j  w[t, j] * act(q[t, j] . k[s])

Provisional choices (documented in the plan):

* weight ``w`` is linear and unconstrained (like DSA's indexer): no softmax or ReLU on ``w``;
* no RoPE on keys (NoPE, ``position: nope`` in configs/indexer.yaml);
* ``key_norm = "rmsnorm"`` applies only RMSNorm on hidden states (shared by query, key,
  and weights); ``"rmsnorm+l2"`` adds L2 normalization to keys (unit norm);
* ``key_mlp = True`` replaces ``W_k`` with a 1024 -> 896 -> 128 (GELU) MLP (~1.0M params).

This module does nothing special with gradients: if the hidden state comes from a
frozen backbone (no grad), only the indexer parameters receive gradients.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_KEY_NORMS = ("rmsnorm", "rmsnorm+l2")
_ACTIVATIONS = ("relu", "linear")


class IndexerHead(nn.Module):
    """Indexer head. Identical interface to ``cr.indexer.provisional``."""

    def __init__(
        self,
        hidden: int = 1024,
        n_heads: int = 16,
        dim: int = 128,
        key_norm: str = "rmsnorm",
        activation: str = "relu",
        key_mlp: bool = False,
        mlp_hidden: int = 896,
    ) -> None:
        super().__init__()
        if key_norm not in _KEY_NORMS:
            raise ValueError(f"key_norm {key_norm!r}: expected {_KEY_NORMS}")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation {activation!r}: expected {_ACTIVATIONS}")
        self.hidden = hidden
        self.n_heads = n_heads
        self.dim = dim
        self.key_norm = key_norm
        self.activation = activation
        self.key_mlp = key_mlp

        self.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.w_q = nn.Linear(hidden, n_heads * dim, bias=False)
        if key_mlp:
            self.w_k: nn.Module = nn.Sequential(
                nn.Linear(hidden, mlp_hidden, bias=False),
                nn.GELU(),
                nn.Linear(mlp_hidden, dim, bias=False),
            )
        else:
            self.w_k = nn.Linear(hidden, dim, bias=False)
        self.w_w = nn.Linear(hidden, n_heads, bias=False)

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_config(cls, cfg: Any = None, *, hidden: int | None = None) -> IndexerHead:
        """Build the head from ``configs/indexer.yaml``.

        ``cfg`` can be a ``cr.config.IndexerCfg``, a ``ResolvedConfig`` (uses
        ``cfg.indexer`` and ``cfg.backbone.hidden_size``), or ``None`` (loads default
        config via ``cr.config.load``). ``hidden`` overrides hidden size (default 1024).
        """
        if cfg is None:
            from cr.config import load

            cfg = load(verbose=False)
        if hasattr(cfg, "indexer"):
            if hidden is None:
                hidden = int(cfg.backbone.hidden_size)
            cfg = cfg.indexer
        return cls(
            hidden=hidden or 1024,
            n_heads=cfg.query_heads,
            dim=cfg.dim,
            key_norm=cfg.key_norm,
            activation=cfg.activation,
            key_mlp=cfg.key_mlp,
        )

    # ------------------------------------------------------------------ projections

    def _prep(self, h: Tensor) -> Tensor:
        """Hidden -> parameter dtype (fp32 during training) -> RMSNorm."""
        return self.norm(h.to(self.w_q.weight.dtype))

    def keys(self, h: Tensor) -> Tensor:
        """[T, hidden] -> [T, d_I]."""
        k = self.w_k(self._prep(h))
        if self.key_norm == "rmsnorm+l2":
            k = F.normalize(k, dim=-1)
        return k

    def queries(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """[T, hidden] -> (q [T, H_I, d_I], w [T, H_I])."""
        x = self._prep(h)
        q = self.w_q(x).view(*x.shape[:-1], self.n_heads, self.dim)
        return q, self.w_w(x)

    # ------------------------------------------------------------------ scoring

    def _act(self, x: Tensor) -> Tensor:
        return torch.relu(x) if self.activation == "relu" else x

    def score(self, q: Tensor, w: Tensor, k: Tensor, chunk: int | None = None) -> Tensor:
        """Exact fp32 reference: sum_t sum_j w[t,j] * act(q[t,j] . k[s]) -> [S].

        ``q`` [T, H_I, d_I], ``w`` [T, H_I], ``k`` [S, d_I]. ``chunk``: context tokens
        (``s``) processed per block; largest tensor is [T * H_I, chunk] (default: full
        context at once). With ``activation = "linear"`` the sum collapses to
        ``(sum_tj w q) . k`` (exact, without materializing activations).
        """
        q = q.float()
        w = w.float()
        k = k.float()
        if self.activation == "linear":
            return k @ (w.unsqueeze(-1) * q).sum(dim=(0, 1))
        qf = q.reshape(-1, q.shape[-1])  # [T*H, d]
        wf = w.reshape(-1)  # [T*H]
        n_s = k.shape[0]
        step = n_s if chunk is None or chunk <= 0 else chunk
        out = [wf @ torch.relu(qf @ k[a : a + step].T) for a in range(0, n_s, step)]
        return out[0] if len(out) == 1 else torch.cat(out)

    def score_batch(
        self, q: Tensor, w: Tensor, k: Tensor, chunk: int = 4096, *, per_question: bool = True
    ) -> Tensor:
        """Scores of multiple questions against ONE context's keys: [B, S].

        ``q`` [B, Tq, H_I, d_I] and ``w`` [B, Tq, H_I] (shorter questions: pad with
        ``w = 0``, contributing zero under both activations), ``k`` [S, d_I].
        With ``per_question = True`` (default) computes one question at a time in
        blocks of ``chunk`` context tokens: largest tensor is [Tq * H_I, chunk], never
        [B, Tq, H_I, S]. With ``False`` computes all questions together per block
        ([B * Tq * H_I, chunk]): faster but uses more memory. Result matches ``score``
        per row. Under autograd each block retains activations for backward (B * Tq * H_I * S
        floats total); for long contexts during training, call in chunks or use
        ``torch.utils.checkpoint``.
        """
        b = q.shape[0]
        if per_question:
            return torch.stack([self.score(q[i], w[i], k, chunk=chunk) for i in range(b)])
        if self.activation == "linear":
            qs = (w.float().unsqueeze(-1) * q.float()).sum(dim=(1, 2))  # [B, d]
            return qs @ k.float().T
        qf = q.float().reshape(b, -1, q.shape[-1])  # [B, Tq*H, d]
        wf = w.float().reshape(b, -1)  # [B, Tq*H]
        kf = k.float()
        out = []
        for a in range(0, kf.shape[0], max(1, chunk)):
            s = torch.relu(qf @ kf[a : a + chunk].T)  # [B, Tq*H, c]
            out.append(torch.einsum("bn,bnc->bc", wf, s))
        return torch.cat(out, dim=1)
