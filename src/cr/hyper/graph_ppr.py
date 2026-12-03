"""Heterogeneous Associative Multi-Hop Graph & Hub-Damped PPR (``HippoRAG 2``-style).

Connects canonical units and high-specificity concepts (codes, acronyms/aliases, entities,
standards, issuers) PLUS explicit intra-document cross-references (``Nota 14``, ``Rif. 10``,
spread tables, figure mentions) into a sparse CSR transition graph.

Crucial mathematical safeguard against **hub bias**:
  - Concept weights use sublinear TF x IDF and prune ultra-high-DF generic stopwords/boilerplate.
  - Transition matrix applies symmetric degree damping ``D^{-alpha} W D^{-(1-alpha)}``
    (``alpha = 0.5``) before row-stochastic normalization, ensuring high-degree generic hubs
    never hijack Personalized PageRank mass away from genuine rare multi-hop bridges.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from cr.hyper.text_clean import (
    canonicalize_code,
    extract_acronyms,
    extract_codes,
    extract_entities,
)


def extract_unit_concepts(
    text: str,
    *,
    issuer: str = "",
    section_path: str = "",
    max_concepts: int = 35,
) -> list[tuple[str, float]]:
    """Extract normalized ``(concept_key, base_weight)`` pairs from one canonical unit."""
    counts: Counter[str] = Counter()
    boosts: dict[str, float] = {}

    for code in extract_codes(text):
        cc = f"code:{canonicalize_code(code)}"
        counts[cc] += 1
        boosts[cc] = max(boosts.get(cc, 1.0), 2.5)

    for acr in extract_acronyms(text):
        ck = f"acr:{acr.lower()}"
        counts[ck] += 1
        boosts[ck] = max(boosts.get(ck, 1.0), 1.6)

    for ent in extract_entities(text, max_entities=max_concepts):
        ek = f"ent:{' '.join(ent.lower().split())}"
        counts[ek] += 1
        boosts[ek] = max(boosts.get(ek, 1.0), 1.3)

    if issuer and len(issuer.strip()) >= 3:
        ik = f"ent:{' '.join(issuer.strip().lower().split())}"
        counts[ik] += 1
        boosts[ik] = max(boosts.get(ik, 1.0), 1.1)

    if section_path:
        for ent in extract_entities(section_path, max_entities=6):
            ek = f"ent:{' '.join(ent.lower().split())}"
            counts[ek] += 1
            boosts[ek] = max(boosts.get(ek, 1.0), 1.0)

    out: list[tuple[str, float]] = []
    for key, tf in counts.most_common(max_concepts):
        sub_tf = 1.0 + math.log(tf)
        out.append((key, sub_tf * boosts.get(key, 1.0)))
    return out


@dataclass
class PPRHit:
    unit_id: int
    score: float
    bridges: list[str]


class AssociativeGraphIndex:
    """Sparse CSR heterogeneous graph supporting <10 ms hub-damped Personalized PageRank."""

    def __init__(
        self,
        unit_ids: Sequence[int],
        unit_doc_ids: Sequence[str],
        concept_to_idx: dict[str, int],
        concept_idf: np.ndarray,
        transition_t: sparse.csr_matrix,  # P^T of shape [N, N] for fast P^T @ p power iter
        unit_concept_mat: sparse.csr_matrix,  # [U, C] incidence for bridge explanations
    ) -> None:
        self.unit_ids = np.asarray(unit_ids, dtype=np.int64)
        self.unit_doc_ids = list(unit_doc_ids)
        self.unit_id_to_pos = {int(uid): i for i, uid in enumerate(self.unit_ids)}
        doc_vocab: dict[str, int] = {}
        u_doc_int = np.empty(len(self.unit_doc_ids), dtype=np.int32)
        for i, did in enumerate(self.unit_doc_ids):
            d_i = doc_vocab.get(did)
            if d_i is None:
                d_i = len(doc_vocab)
                doc_vocab[did] = d_i
            u_doc_int[i] = d_i
        self._doc_to_int = doc_vocab
        self._unit_doc_int = u_doc_int
        self.concept_to_idx = dict(concept_to_idx)
        self.idx_to_concept = [""] * len(concept_to_idx)
        for k, v in concept_to_idx.items():
            self.idx_to_concept[v] = k
        self.concept_idf = np.asarray(concept_idf, dtype=np.float32)
        self.transition_t = transition_t.tocsr()
        self.unit_concept_mat = unit_concept_mat.tocsr()
        self.n_units = len(self.unit_ids)
        self.n_concepts = len(self.concept_to_idx)
        self.n_nodes = self.n_units + self.n_concepts

    @classmethod
    def build(
        cls,
        unit_records: Sequence[tuple[int, str, list[tuple[str, float]]]],
        *,
        xref_edges: Sequence[tuple[int, int, float]] = (),
        alias_edges: Sequence[tuple[str, str, float]] = (),
        hub_alpha: float = 0.50,
        max_concept_df_frac: float = 0.35,
    ) -> AssociativeGraphIndex:
        """Build hub-damped CSR graph from unit concepts, cross-references, and acronym aliases.

        Parameters
        ----------
        unit_records:
            List of ``(unit_id, doc_id, [(concept_key, weight), ...])``.
        xref_edges:
            Directed/undirected explicit unit-to-unit links ``(src_unit_id, dst_unit_id, weight)``.
        alias_edges:
            Concept-to-concept synonym/acronym links ``(concept_a, concept_b, weight)``.
        """
        n_units = len(unit_records)
        if n_units == 0:
            empty = sparse.csr_matrix((0, 0), dtype=np.float32)
            return cls([], [], {}, np.zeros(0, dtype=np.float32), empty, empty)

        unit_ids = [int(r[0]) for r in unit_records]
        unit_doc_ids = [str(r[1]) for r in unit_records]
        u_pos = {uid: i for i, uid in enumerate(unit_ids)}

        # Pass 1: Document/unit frequency per concept to compute IDF and prune boilerplate hubs
        df_counter: Counter[str] = Counter()
        for _, _, concepts in unit_records:
            for ck, _ in concepts:
                df_counter[ck] += 1

        max_df = max(12, int(n_units * max_concept_df_frac)) if n_units >= 25 else n_units + 1
        concept_to_idx: dict[str, int] = {}
        idf_list: list[float] = []
        for ck, df in df_counter.items():
            # Always keep explicit codes; prune ultra-common generic entities
            if df > max_df and not ck.startswith("code:"):
                continue
            concept_to_idx[ck] = len(concept_to_idx)
            idf_list.append(math.log(1.0 + (n_units + 0.5) / (df + 0.5)))

        n_concepts = len(concept_to_idx)
        n_nodes = n_units + n_concepts
        concept_idf = np.asarray(idf_list, dtype=np.float32)

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        uc_rows: list[int] = []
        uc_cols: list[int] = []
        uc_vals: list[float] = []

        # 1) Bipartite Unit <-> Concept edges weighted by TF * IDF
        for i, (_, _, concepts) in enumerate(unit_records):
            for ck, base_w in concepts:
                cidx = concept_to_idx.get(ck)
                if cidx is None:
                    continue
                w = float(base_w) * float(concept_idf[cidx])
                if w <= 0.0:
                    continue
                c_node = n_units + cidx
                rows.extend((i, c_node))
                cols.extend((c_node, i))
                vals.extend((w, w))
                uc_rows.append(i)
                uc_cols.append(cidx)
                uc_vals.append(w)

        # 2) Explicit Unit -> Unit cross-reference / table-spread / footnote edges
        # Asymmetric boost favoring forward jumps while allowing slight backward discovery
        for src_u, dst_u, w in xref_edges:
            si = u_pos.get(int(src_u))
            di = u_pos.get(int(dst_u))
            if si is None or di is None or si == di or w <= 0.0:
                continue
            rows.extend((si, di))
            cols.extend((di, si))
            vals.extend((float(w), float(w) * 0.45))

        # 3) Concept <-> Concept acronym/alias edges
        for ca, cb, w in alias_edges:
            ia = concept_to_idx.get(ca)
            ib = concept_to_idx.get(cb)
            if ia is None or ib is None or ia == ib or w <= 0.0:
                continue
            na, nb = n_units + ia, n_units + ib
            rows.extend((na, nb))
            cols.extend((nb, na))
            vals.extend((float(w), float(w)))

        adj = sparse.coo_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols)),
            shape=(n_nodes, n_nodes),
            dtype=np.float32,
        ).tocsr()
        adj.sum_duplicates()

        # Hub-damped symmetric scaling W_norm = D^{-alpha} W D^{-(1-alpha)}, then row-normalize
        deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
        inv_l = np.where(deg > 0.0, np.power(np.maximum(deg, 1e-12), -float(hub_alpha)), 0.0)
        inv_r = np.where(
            deg > 0.0, np.power(np.maximum(deg, 1e-12), -(1.0 - float(hub_alpha))), 0.0
        )
        damped = sparse.diags(inv_l) @ adj @ sparse.diags(inv_r)
        row_sum = np.asarray(damped.sum(axis=1)).ravel().astype(np.float64)
        inv_row = np.where(row_sum > 0.0, 1.0 / np.maximum(row_sum, 1e-12), 0.0)
        trans = (sparse.diags(inv_row) @ damped).tocsr().astype(np.float32)
        trans_t = trans.transpose().tocsr()

        uc_mat = sparse.coo_matrix(
            (np.asarray(uc_vals, dtype=np.float32), (uc_rows, uc_cols)),
            shape=(n_units, n_concepts),
            dtype=np.float32,
        ).tocsr()

        return cls(
            unit_ids=unit_ids,
            unit_doc_ids=unit_doc_ids,
            concept_to_idx=concept_to_idx,
            concept_idf=concept_idf,
            transition_t=trans_t,
            unit_concept_mat=uc_mat,
        )

    def match_query_concepts(
        self,
        *,
        codes: Sequence[str] = (),
        acronyms: Sequence[str] = (),
        entities: Sequence[str] = (),
        expanded_aliases: dict[str, list[str]] | None = None,
    ) -> dict[int, float]:
        """Map query symbols/entities/aliases to weighted concept node indices."""
        seeds: dict[int, float] = {}

        def _add(key: str, w: float) -> None:
            idx = self.concept_to_idx.get(key)
            if idx is not None:
                idf = float(self.concept_idf[idx])
                seeds[idx] = max(seeds.get(idx, 0.0), w * idf)

        for c in codes:
            _add(f"code:{canonicalize_code(c)}", 3.0)
        for acr in acronyms:
            _add(f"acr:{acr.lower()}", 2.0)
        for ent in entities:
            ek = f"ent:{' '.join(ent.lower().split())}"
            _add(ek, 1.6)
            # Also match sub-phrases if exact multi-word entity isn't a single node
            if ek not in self.concept_to_idx:
                parts = ent.lower().split()
                if len(parts) >= 2:
                    for p in parts:
                        if len(p) >= 4:
                            _add(f"ent:{p}", 0.7)
        if expanded_aliases:
            for acr, exps in expanded_aliases.items():
                _add(f"acr:{acr.lower()}", 1.8)
                for exp in exps:
                    _add(f"ent:{' '.join(exp.lower().split())}", 1.2)
        return seeds

    def personalized_pagerank(
        self,
        *,
        seed_units: dict[int, float] | None = None,
        seed_concepts: dict[int, float] | None = None,
        restart_prob: float = 0.18,
        max_iter: int = 10,
        tol: float = 2e-4,
        top_k: int = 64,
        exclude_seed_units: bool = False,
        cross_doc_boost: float = 1.0,
    ) -> list[PPRHit]:
        """Run hub-damped sparse Personalized PageRank returning activated units & bridge names."""
        if self.n_nodes == 0:
            return []

        seed = np.zeros(self.n_nodes, dtype=np.float32)
        seed_doc_set: set[str] = set()
        seed_unit_positions: set[int] = set()

        if seed_units:
            for uid, w in seed_units.items():
                pos = self.unit_id_to_pos.get(int(uid))
                if pos is not None and w > 0.0:
                    seed[pos] += float(w)
                    seed_unit_positions.add(pos)
                    seed_doc_set.add(self.unit_doc_ids[pos])

        if seed_concepts:
            for cidx, w in seed_concepts.items():
                if 0 <= cidx < self.n_concepts and w > 0.0:
                    seed[self.n_units + int(cidx)] += float(w)

        total_seed = float(seed.sum())
        if total_seed <= 1e-12:
            return []
        seed /= total_seed

        p = seed.copy()
        alpha = float(restart_prob)
        one_minus = 1.0 - alpha

        for _ in range(int(max_iter)):
            p_next = alpha * seed + one_minus * (self.transition_t @ p)
            diff = float(np.abs(p_next - p).sum())
            p = p_next
            if diff < tol:
                break

        unit_scores = p[: self.n_units].copy()
        if exclude_seed_units and seed_unit_positions:
            for pos in seed_unit_positions:
                unit_scores[pos] = 0.0

        # Vectorized cross-doc boost for multi-hop Hop 2 discovery (<0.2ms on 116K units)
        if cross_doc_boost != 1.0 and seed_doc_set:
            seed_d_ints = [self._doc_to_int[d] for d in seed_doc_set if d in self._doc_to_int]
            if seed_d_ints:
                not_seed_doc = ~np.isin(self._unit_doc_int, seed_d_ints)
                unit_scores[not_seed_doc & (unit_scores > 0.0)] *= float(cross_doc_boost)

        nz = np.flatnonzero(unit_scores > 1e-9)
        if nz.size == 0:
            return []
        k = min(int(top_k), int(nz.size))
        top_local = nz[np.argpartition(-unit_scores[nz], k - 1)[:k]]
        top_local = top_local[np.argsort(-unit_scores[top_local])]

        # Extract top activated concepts to explain which bridges linked seeds -> target
        concept_scores = p[self.n_units :]
        hits: list[PPRHit] = []
        for pos in top_local:
            row = self.unit_concept_mat.getrow(int(pos))
            bridges: list[str] = []
            if row.nnz > 0:
                c_idx = row.indices
                c_act = concept_scores[c_idx] * row.data
                best_c = c_idx[np.argsort(-c_act)[:4]]
                bridges = [
                    self.idx_to_concept[int(ci)] for ci in best_c if concept_scores[int(ci)] > 0
                ]
            hits.append(
                PPRHit(
                    unit_id=int(self.unit_ids[int(pos)]),
                    score=float(unit_scores[int(pos)]),
                    bridges=bridges,
                )
            )
        return hits

    def top_bridge_concepts_for_units(
        self,
        unit_ids: Sequence[int],
        *,
        exclude_concepts: set[str] | None = None,
        top_k: int = 8,
    ) -> list[tuple[str, float]]:
        """Return highest-IDF concepts present in ``unit_ids`` (for Hop-2 query formulation)."""
        excl = exclude_concepts or set()
        scores: dict[int, float] = {}
        for uid in unit_ids:
            pos = self.unit_id_to_pos.get(int(uid))
            if pos is None:
                continue
            row = self.unit_concept_mat.getrow(pos)
            for ci, w in zip(row.indices, row.data, strict=False):
                cname = self.idx_to_concept[int(ci)]
                if cname in excl:
                    continue
                scores[int(ci)] = scores.get(int(ci), 0.0) + float(w)
        ranked = sorted(scores.items(), key=lambda x: -x[1])[: int(top_k)]
        return [(self.idx_to_concept[ci], sc) for ci, sc in ranked]

    # ------------------------------------------------------------------
    # Disk Persistence
    # ------------------------------------------------------------------

    def save(self, out_dir: Path | str) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(d / "graph_transition_t.npz", self.transition_t)
        sparse.save_npz(d / "graph_unit_concepts.npz", self.unit_concept_mat)
        np.savez_compressed(
            d / "graph_arrays.npz",
            unit_ids=self.unit_ids,
            concept_idf=self.concept_idf,
        )
        meta = {
            "unit_doc_ids": self.unit_doc_ids,
            "concepts": self.idx_to_concept,
        }
        (d / "graph_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, out_dir: Path | str) -> AssociativeGraphIndex:
        d = Path(out_dir)
        trans_t = sparse.load_npz(d / "graph_transition_t.npz")
        uc_mat = sparse.load_npz(d / "graph_unit_concepts.npz")
        arrs = np.load(d / "graph_arrays.npz")
        meta = json.loads((d / "graph_meta.json").read_text(encoding="utf-8"))
        concepts = meta["concepts"]
        concept_to_idx = {c: i for i, c in enumerate(concepts)}
        return cls(
            unit_ids=arrs["unit_ids"],
            unit_doc_ids=meta["unit_doc_ids"],
            concept_to_idx=concept_to_idx,
            concept_idf=arrs["concept_idf"],
            transition_t=trans_t,
            unit_concept_mat=uc_mat,
        )
