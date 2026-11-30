"""Ricerca globale ModernColBERT su vettori per token e finestre mobili di output."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

REPO = "lightonai/GTE-ModernColBERT-v1"
REV = "25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639"
TILE = 32
PASSO = 224


class Encoder:
    def __init__(self):
        path = Path(snapshot_download(REPO, revision=REV, local_files_only=True))
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(
                path, local_files_only=True, attn_implementation="sdpa", dtype=torch.float16
            )
            .eval()
            .cuda()
        )
        self.proj = (
            load_file(str(path / "1_Dense/model.safetensors"))["linear.weight"].half().cuda()
        )
        config = json.loads((path / "config_sentence_transformers.json").read_text("utf8"))
        self.query_length = config["query_length"]
        assert not config["do_query_expansion"]
        self.qmark, self.dmark = [
            self.tok.convert_tokens_to_ids(config[n]) for n in ("query_prefix", "document_prefix")
        ]
        assert self.qmark != self.dmark and self.tok.unk_token_id not in (self.qmark, self.dmark)

    @torch.inference_mode()
    def batch(self, gruppi, marker):
        lunghezze = [len(g) + 3 for g in gruppi]
        ids = torch.full((len(gruppi), max(lunghezze)), self.tok.pad_token_id, dtype=torch.long)
        for i, g in enumerate(gruppi):
            ids[i, : lunghezze[i]] = torch.tensor(
                [self.tok.cls_token_id, marker, *g, self.tok.sep_token_id]
            )
        mask = torch.arange(ids.shape[1])[None] < torch.tensor(lunghezze)[:, None]
        h = self.model(input_ids=ids.cuda(), attention_mask=mask.cuda()).last_hidden_state
        return F.normalize(F.linear(h, self.proj).float(), dim=-1).half()

    def query(self, testo):
        ids = self.tok(testo, add_special_tokens=False)["input_ids"][: self.query_length - 3]
        return self.batch([ids], self.qmark)[0]

    def documento(self, testo):
        enc = self.tok(testo, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        ids, off = enc["input_ids"], np.array(enc["offset_mapping"], np.int64).reshape(-1, 2)
        # Si conserva ciascun token una volta, con 32 token di contesto per lato.
        vettori = torch.empty((len(ids), 128), device="cuda", dtype=torch.float16)
        centri = list(range(0, len(ids), PASSO))
        for j in range(0, len(centri), 32):
            blocchi = []
            meta = []
            for a in centri[j : j + 32]:
                b = min(a + PASSO, len(ids))
                s = max(0, a - 32)
                blocchi.append(ids[s : min(len(ids), b + 32)])
                meta.append((a, b, 2 + a - s))
            h = self.batch(blocchi, self.dmark)
            for i, (a, b, p) in enumerate(meta):
                vettori[a:b] = h[i, p : p + b - a]
        return vettori, off


class Indice:
    @torch.inference_mode()
    def __init__(self, corpus, encoder):
        self.corpus = corpus
        vec, masks, tiles, spans = [], [], [], []
        inizio_tile = 0
        for d, doc in enumerate(corpus.doc_ids):
            v, off = encoder.documento(corpus.testi[doc])
            if not len(off):
                continue
            s, e = corpus.limiti[d : d + 2]
            pos = (off[:, 0] + off[:, 1]) // 2
            qw = np.minimum(np.searchsorted(corpus.offsets[d][:, 1], pos, side="right"), e - s - 1)
            ok = (~corpus.esclusi[s + qw]) & (off[:, 1] > off[:, 0])
            pad = (-len(off)) % TILE
            vec.append(F.pad(v, (0, 0, 0, pad)))
            masks.append(torch.from_numpy(np.pad(ok, (0, pad))).cuda())
            n_tile = (len(off) + pad) // TILE
            for t in range(max(1, n_tile - 2)):
                fine = min(len(off), (t + 3) * TILE)
                centro = (t * TILE + fine - 1) // 2
                a = int(s + np.clip(qw[centro] - 48, 0, max(e - s - 96, 0)))
                tiles.append([inizio_tile + min(t + i, n_tile - 1) for i in range(3)])
                spans.append((d, a, min(a + 96, int(e))))
            inizio_tile += n_tile
        self.vec = torch.cat(vec)
        self.ok = torch.cat(masks)
        self.tiles = torch.tensor(tiles, device="cuda")
        self.spans = np.asarray(spans)
        self.docs = torch.as_tensor(self.spans[:, 0], device="cuda")

    @torch.inference_mode()
    def cerca(self, q, lp, n=160):
        pool = []
        for a in range(0, len(self.vec), 131072):
            sim = q @ self.vec[a : a + 131072].T
            sim.masked_fill_(~self.ok[None, a : a + 131072], float("-inf"))
            pool.append(sim.reshape(len(q), -1, TILE).amax(2))
        massimi = torch.cat(pool, dim=1)
        t = self.tiles
        max96 = torch.maximum(
            torch.maximum(massimi[:, t[:, 0]], massimi[:, t[:, 1]]), massimi[:, t[:, 2]]
        )
        score = max96.float().sum(0)
        validi = torch.isfinite(score)
        prior = torch.as_tensor(lp, device="cuda", dtype=torch.float32)
        score += 0.5 * score[validi].std(unbiased=False) * prior[self.docs]
        sc = score.cpu().numpy()
        visti = defaultdict(set)
        out = []
        for i in np.argsort(-sc, kind="stable"):
            if not np.isfinite(sc[i]):
                break
            d, a, b = map(int, self.spans[i])
            c = (a + b) // 2
            cella = c // 48
            if any(abs(c - p) < 48 for k in (cella - 1, cella, cella + 1) for p in visti[(d, k)]):
                continue
            visti[(d, cella)].add(c)
            out.append((d, a, b))
            if len(out) == n:
                break
        return out


def alterna(base, sem):
    out, visti = [], set()
    for coppia in zip_longest(base, sem):
        for w in coppia:
            if w is not None and tuple(w[:3]) not in visti:
                out.append(w)
                visti.add(tuple(w[:3]))
    return out
