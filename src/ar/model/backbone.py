"""Backbone Qwen3.5-0.8B congelato, troncato a L, senza LM head.

Firma di riferimento: docs/01-architettura-e-repository.md §``ar.model.backbone``.
Compiti: M0-S1-T2 (caricamento, troncamento, ``encode``, ``full_attention_layers``);
``encode_prefix`` e ``encode_continuation`` arrivano in M1-S4-T2.

Il troncamento scarta i decoder layer dopo L e la LM head. ``encode`` restituisce
l'hidden state **in uscita dal layer L, prima della norma finale**: coincide con
``hidden_states[L]`` del modello intero (criterio di accettazione di M0-S1-T2).
I layer di attenzione piena sotto L, da V2, sono 3, 7, 11 (0-based) per L = 12.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from ar.config import BackboneCfg

NI = NotImplementedError

__all__ = ["Backbone"]


def sdpa_senza_gqa_nativo() -> bool:
    """Fa espandere le KV a 8 teste a transformers prima di ``sdpa`` (niente ``enable_gqa``).

    Con ``enable_gqa=True`` torch 2.11 (cu128, sm_86, head_dim 256) ripiega sul backend
    **MATH**, che costa O(n^2) memoria: a L = 16 gia` 16K token vanno in OOM sulla 3090
    (sonda del 2026-11-23). Con ``repeat_kv`` il backend *efficient* e` lineare (a 32K,
    1,3 GiB invece di 32 GiB). Ritorna True se ha applicato la modifica.
    """
    try:
        from transformers.integrations import sdpa_attention as sa
    except Exception:
        return False
    if not hasattr(sa, "use_gqa_in_sdpa"):
        return False
    sa.use_gqa_in_sdpa = lambda *args, **kwargs: False
    return True


class Backbone:
    """Modello congelato (``torch.no_grad``) troncato ai layer 1..L."""

    def __init__(
        self,
        cfg: BackboneCfg,
        *,
        device: str | None = None,
        attn_impl: str | None = None,
        revision: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        self.cfg = cfg
        self.L = cfg.layer
        impl = attn_impl or cfg.attn_impl
        kwargs = dict(
            revision=revision or cfg.revision or None,
            dtype=getattr(torch, cfg.dtype),
            device_map=device,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model, attn_implementation=impl, **kwargs
            )
        except (ImportError, ValueError) as errore:
            # V5: su Windows/sm_86 FlashAttention 2 non si compila (CUDA 13.0 contro i
            # binari cu128). Si cade su sdpa (backend flash dentro torch), poi eager.
            impl = "sdpa" if impl != "sdpa" else "eager"
            print(
                f"[backbone] attn_impl '{self.cfg.attn_impl}' non disponibile: {errore}\n"
                f"[backbone] si' usa '{impl}' (numero nel record di V5)",
                file=sys.stderr,
            )
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model, attn_implementation=impl, **kwargs
            )
        self.da_modello(model, cfg, attn_impl=impl)

    # ------------------------------------------------------------------ costruzione

    def da_modello(
        self, model, cfg: BackboneCfg | None = None, *, attn_impl: str = "eager"
    ) -> None:
        """Applica il troncamento a un modello gia` caricato (usato anche dai test).

        Non e` un ``@classmethod`` per non importare torch nel modulo a livello di
        import: i test numerici importano ``ar.model.backbone`` anche senza GPU.
        """
        from torch import nn

        cfg = cfg or getattr(self, "cfg", None)
        if cfg is None:
            raise ValueError("da_modello: serve una BackboneCfg (costruttore o argomento)")
        self.cfg = cfg
        self.L = cfg.layer
        self.attn_impl = attn_impl
        self.layers_attr = cfg.layers_attr
        if attn_impl == "sdpa":
            sdpa_senza_gqa_nativo()

        contenitore, nome, layers = self._localizza_layer(model, self.layers_attr)
        n_totale = len(layers)
        if self.L < 1 or n_totale < self.L:
            raise ValueError(f"L={self.L} fuori range: il modello ha {n_totale} layer")

        # 1) scarta i layer dopo L (libera memoria) 2) scarta la LM head
        setattr(contenitore, nome, nn.ModuleList(list(layers)[: self.L]))
        del layers
        for nome in ("lm_head", "score", "classifier"):
            if hasattr(model, nome):
                delattr(model, nome)

        self.model = model
        self.text_model = model.model if hasattr(model, "model") else model
        self.embed_tokens: nn.Embedding = self.text_model.embed_tokens
        self.layers: nn.ModuleList = self.text_model.layers
        self.rotary_emb = self.text_model.rotary_emb

        # 3) cattura l'uscita del layer L, che e` l'ingresso della norma finale
        self._catturato: dict[str, object] = {}
        norma = getattr(self.text_model, "norm", None)
        if norma is not None:

            def _pre_norm(_m, args):
                self._catturato["h"] = args[0]

            norma.register_forward_pre_hook(_pre_norm)
        self.norm_finale = norma
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ copia locale

    def salva_copia(self, locale) -> Path:
        """Scrive la copia troncata (pesi + cfg + metadati) in ``locale``.

        Accettazione di M0-S1-T2: *copia troncata del modello salvata in locale*; docs/01
        §Struttura: ``data/modelli`` = "la copia troncata del modello, usata dai job che
        girano su un'altra macchina con la GPU". Il file si carica offline (V12).
        """
        import dataclasses

        import torch

        locale = Path(locale)
        locale.parent.mkdir(parents=True, exist_ok=True)

        # transformers installa hook di cattura dell'uscita sui moduli: le funzioni locali
        # non si picklano. Si staccano per il salvataggio e si rimettono dopo; in carica-
        # mento ``da_copia`` riapplica il proprio hook (``da_modello``).
        hook_staccati: list[tuple] = []
        for modulo in self.model.modules():
            for attributo in ("_forward_hooks", "_forward_pre_hooks"):
                tabella = getattr(modulo, attributo, None)
                if tabella:
                    hook_staccati.append((modulo, attributo, dict(tabella)))
                    tabella.clear()
        try:
            torch.save(
                {
                    "modello": self.model,
                    "L": self.L,
                    "cfg": dataclasses.asdict(self.cfg),
                    "attn_impl": self.attn_impl,
                    "layers_attr": self.layers_attr,
                    "parametri": self.parametri,
                },
                locale,
            )
        finally:
            for modulo, attributo, tabella in hook_staccati:
                getattr(modulo, attributo).update(tabella)
        return locale

    @classmethod
    def da_copia(
        cls,
        locale,
        *,
        cfg=None,
        device: str | None = None,
        attn_impl: str | None = None,
    ) -> Backbone:
        """Carica una copia troncata salvata da :meth:`salva_copia`, senza rete."""
        import dataclasses

        import torch

        from ar.config import AttentionFactsCfg, BackboneCfg

        fardello = torch.load(Path(locale), map_location=device or "cpu", weights_only=False)
        if cfg is None:
            grezzo = dict(fardello["cfg"])
            nomi = {f.name for f in dataclasses.fields(BackboneCfg)}
            campi = {k: v for k, v in grezzo.items() if k in nomi}
            if isinstance(campi.get("attention"), dict):
                campi["attention"] = AttentionFactsCfg(**campi["attention"])
            cfg = BackboneCfg(**campi)
        oggetto = cls.__new__(cls)
        oggetto.da_modello(
            fardello["modello"],
            cfg,
            attn_impl=attn_impl or fardello.get("attn_impl") or "eager",
        )
        if device:
            oggetto.model.to(device)
        return oggetto

    @staticmethod
    def _localizza_layer(model, layers_attr: str):
        """(contenitore, nome, ModuleList) dei decoder layer, da ``backbone.layers_attr``."""
        padre, _, nome = layers_attr.rpartition(".")
        obj = model
        if padre:
            for pezzo in padre.split("."):
                obj = getattr(obj, pezzo, None)
                if obj is None:
                    raise AttributeError(f"percorso dei layer '{layers_attr}' non trovato")
        layers = getattr(obj, nome, None)
        if layers is None:
            raise AttributeError(f"percorso dei layer '{layers_attr}' non trovato")
        return obj, nome, layers

    # --------------------------------------------------------------------- contratti

    def encode(
        self,
        input_ids,
        *,
        pixel_values=None,
        image_grid=None,
        attention_mask=None,
    ):
        """Hidden state in uscita dal layer L: ``[T, 1024]`` bf16. Nessuna LM head.

        Il valore e` preso prima della norma finale, cosi coincide con
        ``hidden_states[L]`` del modello intero (M0-S1-T2).
        """
        import torch

        if pixel_values is not None or image_grid is not None:
            raise NI("M5-S14-T2: sequenza multimodale (token visivi)")
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)

        with torch.no_grad():
            self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        h = self._catturato.get("h")
        if h is None:
            raise RuntimeError("il forward non ha prodotto l'uscita del layer L")
        return h

    def full_attention_layers(self) -> list[int]:
        """Indici 0-based dei layer di attenzione piena fino a L (dal config, V2)."""
        return [i for i in self.cfg.full_attention_layers if i < self.L]

    def n_question_head_kv(self) -> tuple[int, int]:
        """(teste Q, teste KV) dei layer di attenzione piena: servono alle QRHead (M1)."""
        att = self.cfg.attention
        return att.n_query_heads, att.n_kv_heads

    def encode_prefix(self, input_ids):
        """KV dei layer di attenzione piena + stato DeltaNet, da riusare."""
        raise NI("M1-S4-T2")

    def encode_continuation(self, cache, input_ids):
        """Hidden state al layer L dei soli token nuovi, condizionati sul prefisso."""
        raise NI("M1-S4-T2")

    # ------------------------------------------------------------------ utilita

    @property
    def parametri(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def throughput(self, n_tokens: int, *, device: str = "cuda", reps: int = 3) -> dict:
        """Token/s nel forward fino a L, senza cache. Misura grezza per M0-S1-T2."""
        import time

        import torch

        ids = torch.randint(0, 1000, (1, n_tokens), device=device)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()  # picco di QUESTA misura
        for _ in range(max(1, reps - 1)):
            self.encode(ids)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            self.encode(ids)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
        out = {
            "L": self.L,
            "token": n_tokens,
            "secondi": round(dt, 3),
            "token_s": int(n_tokens / dt),
        }
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            out["picco_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20)
        return out

    def __repr__(self) -> str:
        head_dim = self.cfg.attention.head_dim
        return (
            f"Backbone({self.cfg.model}, L={self.L}, {self.parametri:,} parametri, "
            f"head_dim={head_dim}, attn={self.attn_impl}, sqrt scaling="
            f"{1 / math.sqrt(head_dim):.5f})"
        )
