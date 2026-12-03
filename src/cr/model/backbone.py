"""Frozen Qwen3.5-0.8B backbone, truncated at layer L, with no LM head.

Reference contract: docs/01-architecture-and-repository.md §``cr.model.backbone``.
Tasks: M0-S1-T2 (loading, truncation, ``encode``, ``full_attention_layers``);
``encode_prefix`` and ``encode_continuation`` arrive in M1-S4-T2.

Truncation drops decoder layers after L and the LM head. ``encode`` returns
the hidden state **at the output of layer L, before the final norm**: it matches
``hidden_states[L]`` of the full model (M0-S1-T2 acceptance criterion).
From V2, full-attention layers below L=12 are 3, 7, 11 (0-based).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from cr.config import BackboneCfg

NI = NotImplementedError

__all__ = ["Backbone", "sdpa_without_native_gqa"]


def sdpa_without_native_gqa() -> bool:
    """Make transformers expand KV to 8 heads before ``sdpa`` (disabling ``enable_gqa``).

    With ``enable_gqa=True`` torch 2.11 (cu128, sm_86, head_dim 256) falls back to the
    **MATH** backend, which costs O(n^2) memory: at L=16, 16K tokens already OOM on a 3090
    (probe of 2026-11-23). With ``repeat_kv``, the *efficient* backend is linear
    (1.3 GiB vs 32 GiB at 32K). Returns True if the patch was applied.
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
    """Frozen model (``torch.no_grad``) truncated to layers 1..L."""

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
        except (ImportError, ValueError) as err:
            # V5: on Windows/sm_86 FlashAttention 2 does not compile (CUDA 13.0 vs cu128).
            # Fall back to sdpa (torch flash backend), then eager.
            impl = "sdpa" if impl != "sdpa" else "eager"
            print(
                f"[backbone] attn_impl '{self.cfg.attn_impl}' unavailable: {err}\n"
                f"[backbone] falling back to '{impl}' (recorded in V5)",
                file=sys.stderr,
            )
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model, attn_implementation=impl, **kwargs
            )
        self.from_model(model, cfg, attn_impl=impl)

    # ------------------------------------------------------------------ construction

    def from_model(
        self, model, cfg: BackboneCfg | None = None, *, attn_impl: str = "eager"
    ) -> None:
        """Apply truncation to an already-loaded model (also used by tests).

        Not a ``@classmethod`` so importing ``cr.model.backbone`` does not import torch
        at module import time: numeric tests can run without a GPU.
        """
        from torch import nn

        cfg = cfg or getattr(self, "cfg", None)
        if cfg is None:
            raise ValueError("from_model: requires a BackboneCfg (constructor or argument)")
        self.cfg = cfg
        self.L = cfg.layer
        self.attn_impl = attn_impl
        self.layers_attr = cfg.layers_attr
        if attn_impl == "sdpa":
            sdpa_without_native_gqa()

        container, attr_name, layers = self._locate_layers(model, self.layers_attr)
        total = len(layers)
        if self.L < 1 or total < self.L:
            raise ValueError(f"L={self.L} out of range: model has {total} layers")

        # 1) drop layers after L (free memory) 2) drop LM head
        setattr(container, attr_name, nn.ModuleList(list(layers)[: self.L]))
        del layers
        for head_attr in ("lm_head", "score", "classifier"):
            if hasattr(model, head_attr):
                delattr(model, head_attr)

        self.model = model
        self.text_model = model.model if hasattr(model, "model") else model
        self.embed_tokens: nn.Embedding = self.text_model.embed_tokens
        self.layers: nn.ModuleList = self.text_model.layers
        self.rotary_emb = self.text_model.rotary_emb

        # 3) capture layer-L output, which is the input to the final norm
        self._captured: dict[str, object] = {}
        norm = getattr(self.text_model, "norm", None)
        if norm is not None:

            def _pre_norm(_m, args):
                self._captured["h"] = args[0]

            norm.register_forward_pre_hook(_pre_norm)
        self.final_norm = norm
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ local copy

    def save_copy(self, local_path) -> Path:
        """Write truncated copy (weights + cfg + metadata) to ``local_path``.

        M0-S1-T2 acceptance: *truncated model copy saved locally*; docs/01
        §Structure: ``data/models`` = truncated model copy used by GPU jobs.
        Loads offline (V12).
        """
        import dataclasses

        import torch

        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)

        # transformers attaches local capture hooks to modules, which cannot be pickled.
        # Detach for saving and restore afterward; ``from_copy`` reattaches via ``from_model``.
        detached_hooks: list[tuple] = []
        for module in self.model.modules():
            for attr in ("_forward_hooks", "_forward_pre_hooks"):
                table = getattr(module, attr, None)
                if table:
                    detached_hooks.append((module, attr, dict(table)))
                    table.clear()
        try:
            torch.save(
                {
                    "model": self.model,
                    "L": self.L,
                    "cfg": dataclasses.asdict(self.cfg),
                    "attn_impl": self.attn_impl,
                    "layers_attr": self.layers_attr,
                    "params": self.params,
                },
                local_path,
            )
        finally:
            for module, attr, table in detached_hooks:
                getattr(module, attr).update(table)
        return local_path

    @classmethod
    def from_copy(
        cls,
        local_path,
        *,
        cfg=None,
        device: str | None = None,
        attn_impl: str | None = None,
    ) -> Backbone:
        """Load a truncated copy saved by :meth:`save_copy`, offline."""
        import dataclasses

        import torch

        from cr.config import AttentionFactsCfg, BackboneCfg, VisionCfg

        bundle = torch.load(Path(local_path), map_location=device or "cpu", weights_only=False)
        if cfg is None:
            raw = dict(bundle["cfg"])
            # Support legacy Italian keys in existing saved copies on disk.
            if "layers_attr_multimodale" in raw and "layers_attr_multimodal" not in raw:
                raw["layers_attr_multimodal"] = raw.pop("layers_attr_multimodale")
            if "torre_visiva" in raw and "vision_tower" not in raw:
                raw["vision_tower"] = raw.pop("torre_visiva")
            field_names = {f.name for f in dataclasses.fields(BackboneCfg)}
            fields_dict = {k: v for k, v in raw.items() if k in field_names}
            if isinstance(fields_dict.get("attention"), dict):
                att = dict(fields_dict["attention"])
                if "verificato_in" in att and "verified_in" not in att:
                    att["verified_in"] = att.pop("verificato_in")
                fields_dict["attention"] = AttentionFactsCfg(**att)
            if isinstance(fields_dict.get("vision"), dict):
                vis = dict(fields_dict["vision"])
                if "token_per_page" in vis and "tokens_per_page" not in vis:
                    vis["tokens_per_page"] = tuple(vis.pop("token_per_page"))
                fields_dict["vision"] = VisionCfg(**vis)
            cfg = BackboneCfg(**fields_dict)
        obj = cls.__new__(cls)
        model_obj = bundle.get("model") if "model" in bundle else bundle["modello"]
        obj.from_model(
            model_obj,
            cfg,
            attn_impl=attn_impl or bundle.get("attn_impl") or "eager",
        )
        if device:
            obj.model.to(device)
        return obj

    @staticmethod
    def _locate_layers(model, layers_attr: str):
        """(container, attr_name, ModuleList) of decoder layers from ``backbone.layers_attr``."""
        parent, _, name = layers_attr.rpartition(".")
        obj = model
        if parent:
            for part in parent.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    raise AttributeError(f"layers path '{layers_attr}' not found")
        layers = getattr(obj, name, None)
        if layers is None:
            raise AttributeError(f"layers path '{layers_attr}' not found")
        return obj, name, layers

    # --------------------------------------------------------------------- contracts

    def encode(
        self,
        input_ids,
        *,
        pixel_values=None,
        image_grid=None,
        attention_mask=None,
    ):
        """Hidden state output from layer L: ``[T, 1024]`` bf16. No LM head.

        Captured before the final norm so it matches ``hidden_states[L]`` of the
        full model (M0-S1-T2).
        """
        import torch

        if pixel_values is not None or image_grid is not None:
            raise NI("M5-S14-T2: multimodal sequence (visual tokens)")
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)

        with torch.no_grad():
            self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        h = self._captured.get("h")
        if h is None:
            raise RuntimeError("forward pass did not produce layer-L output")
        return h

    def full_attention_layers(self) -> list[int]:
        """0-based indices of full-attention layers below L (from config, V2)."""
        return [i for i in self.cfg.full_attention_layers if i < self.L]

    def n_question_head_kv(self) -> tuple[int, int]:
        """(Q heads, KV heads) of full-attention layers: used by QRHead (M1)."""
        att = self.cfg.attention
        return att.n_query_heads, att.n_kv_heads

    def encode_prefix(self, input_ids):
        """Full-attention KV cache + DeltaNet recurrent state for reuse."""
        raise NI("M1-S4-T2")

    def encode_continuation(self, cache, input_ids):
        """Hidden state at layer L for new tokens conditioned on prefix."""
        raise NI("M1-S4-T2")

    # ------------------------------------------------------------------ utilities

    @property
    def params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def throughput(self, n_tokens: int, *, device: str = "cuda", reps: int = 3) -> dict:
        """Tokens/s for forward pass up to L without cache. Raw benchmark for M0-S1-T2."""
        import time

        import torch

        ids = torch.randint(0, 1000, (1, n_tokens), device=device)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()  # peak for THIS measurement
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
            "tokens": n_tokens,
            "seconds": round(dt, 3),
            "tokens_per_s": int(n_tokens / dt),
        }
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            out["peak_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20)
        return out

    def __repr__(self) -> str:
        head_dim = self.cfg.attention.head_dim
        return (
            f"Backbone({self.cfg.model}, L={self.L}, {self.params:,} params, "
            f"head_dim={head_dim}, attn={self.attn_impl}, sqrt scaling="
            f"{1 / math.sqrt(head_dim):.5f})"
        )
