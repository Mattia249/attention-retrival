"""IndexerHead: proiezioni di query, key e pesi dell'indexer (stadio 1).

Fase: M3-S10-T1.
Contratto: docs/01-architettura-e-repository.md#arindexerhead-m3-versione-provvisoria-in-m2
e docs/05-numeri-di-riferimento.md (§1, §7): ~2,3M parametri con i default
(query 2,1M, key 0,13M, pesi 0,02M).

Struttura: RMSNorm sull'hidden state (1024), poi

* ``W_q``: 1024 -> H_I * d_I (16 x 128), una query per testa dell'indexer;
* ``W_k``: 1024 -> d_I (128), UNA sola key per token (condivisa dalle teste);
* ``W_w``: 1024 -> H_I (16), il peso di ogni testa.

Punteggio di un token ``s`` del contesto per una domanda con token ``t``::

    score[s] = somma_t somma_j  w[t, j] * act(q[t, j] . k[s])

Scelte provvisorie (da annotare nel piano):

* il peso ``w`` e' lineare e non vincolato (come nell'indexer di DSA): nessuna softmax
  ne' ReLU su ``w``;
* nessuna RoPE sulle key (NoPE, ``position: nope`` in configs/indexer.yaml);
* ``key_norm = "rmsnorm"`` significa solo la RMSNorm sull'hidden (comune a query, key e
  pesi); ``"rmsnorm+l2"`` aggiunge la normalizzazione L2 della key (norma unitaria);
* ``key_mlp = True`` sostituisce ``W_k`` con un MLP 1024 -> 896 -> 128 (GELU), ~1,0M
  parametri.

Il modulo non fa nulla di speciale per i gradienti: se l'hidden state arriva dal backbone
congelato (senza grad) i soli gradienti sono quelli dei parametri dell'indexer.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_KEY_NORMS = ("rmsnorm", "rmsnorm+l2")
_ACTIVATIONS = ("relu", "linear")


class IndexerHead(nn.Module):
    """Testa dell'indexer. Interfaccia identica a ``ar.indexer.provisional``."""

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
            raise ValueError(f"key_norm {key_norm!r}: attesi {_KEY_NORMS}")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation {activation!r}: attese {_ACTIVATIONS}")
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

    # ------------------------------------------------------------------ costruzione

    @classmethod
    def from_config(cls, cfg: Any = None, *, hidden: int | None = None) -> IndexerHead:
        """Costruisce la testa da ``configs/indexer.yaml``.

        ``cfg`` puo' essere una ``ar.config.IndexerCfg``, una ``ResolvedConfig`` (si usa
        ``cfg.indexer`` e ``cfg.backbone.hidden_size``) oppure ``None`` (si carica la
        config di default con ``ar.config.load``). ``hidden`` forza la dimensione
        dell'hidden state (default: quella del backbone, 1024).
        """
        if cfg is None:
            from ar.config import load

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

    # ------------------------------------------------------------------ proiezioni

    def _prep(self, h: Tensor) -> Tensor:
        """Hidden -> dtype dei parametri (fp32 in training) -> RMSNorm."""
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

    # ------------------------------------------------------------------ punteggio

    def _act(self, x: Tensor) -> Tensor:
        return torch.relu(x) if self.activation == "relu" else x

    def score(self, q: Tensor, w: Tensor, k: Tensor, chunk: int | None = None) -> Tensor:
        """Riferimento esatto in fp32: somma_t somma_j w[t,j] * act(q[t,j] . k[s]) -> [S].

        ``q`` [T, H_I, d_I], ``w`` [T, H_I], ``k`` [S, d_I]. ``chunk``: numero di token del
        contesto (``s``) per volta; il tensore piu' grande e' [T * H_I, chunk] (default:
        tutto il contesto in una volta). Con ``activation = "linear"`` la somma collassa a
        ``(somma_tj w q) . k`` (esatto, senza materializzare nulla).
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
        """Punteggi di piu' domande contro le key di UN contesto: [B, S].

        ``q`` [B, Tq, H_I, d_I] e ``w`` [B, Tq, H_I] (domande piu' corte: padding con
        ``w = 0``, che contribuisce zero con entrambe le attivazioni), ``k`` [S, d_I].
        Con ``per_question = True`` (default) si calcola una domanda per volta e a blocchi
        di ``chunk`` token del contesto: il tensore piu' grande e' [Tq * H_I, chunk], mai
        [B, Tq, H_I, S]. Con ``False`` si calcolano tutte insieme per blocco
        ([B * Tq * H_I, chunk]): piu' veloce ma con piu' memoria. Il risultato e'
        identico a ``score`` per ogni riga. Con autograd attivo ogni blocco tiene le sue
        attivazioni per il backward (B * Tq * H_I * S float in totale): per contesti lunghi
        in training conviene chiamare in sezioni o con ``torch.utils.checkpoint``.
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
