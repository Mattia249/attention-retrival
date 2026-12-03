"""Probe 3 (part 1): final DeltaNet recurrent states per document from a single continuous pass.

For each training document (cache ``data/hidden/train-L12-w32k``) and dev document
(``qwen3.5-0.8b-L12-w32k``), tokenizes text identically to the rest of the repo (verified
offsets), runs ONE continuous chunked prefill with state caching (``cr.model.prefill`` via
``cr.model.deltanet_state``), and saves the final state of the 9 DeltaNet layers below layer 12
(0,1,2,4,5,6,8,9,10): fp32 ``[9, 16, 128, 128]`` (~9.4 MB). Resumable (skips existing files),
atomic writes, process-shardable via ``--shard i --n-shard N`` (longest documents distributed
round-robin).

Documents exceeding the model position limit (262144 tokens) cannot be processed in one stream:
saved states cover the LAST 262144 tokens (logged via ``info.start > 0``).

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/probe3_states.py --shard 0 --n-shard 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_system import _process_priority  # noqa: E402

HIDDEN_TRAIN = ROOT / "data/hidden/train-L12-w32k"
HIDDEN_DEV = ROOT / "data/hidden/qwen3.5-0.8b-L12-w32k"
OUT = ROOT / "runs/2026-11-27-sonda3"


def gpu_guard(caller: str) -> None:
    """Variant of ``reject_if_strata_active`` checking GPU usage, compute processes, and WSL.

    Port 8080 may be held by a non-GPU file-transfer process (e.g., pythonw ``server.py`` with 0
    GPU memory), so port presence alone is not treated as a blocker here.
    """
    from cr.gpu_guard import FREE_MIB_THRESHOLD, GpuBusyError, status

    s = status()
    if (
        any("strata" in x.lower() or "llama" in x.lower() for x in s["compute_processes"])
        or (s["gpu_used_mib"] or 0) > FREE_MIB_THRESHOLD
        or s["compute_processes"]
        or s["wsl_active"]
    ):
        raise GpuBusyError(f"{caller}: GPU busy: {s}")
    print(f"[GPU guard] free (port 8080 occupied by unrelated process: {s['strata_listening']}): {s}", flush=True)


def list_documents() -> list[tuple[str, str, int]]:
    """Return ``[(doc_id, split, n_tokens)]`` for train + dev sorted longest first."""
    from cr.train import hidden as H

    entries = []
    for name, directory in (("train", HIDDEN_TRAIN), ("dev", HIDDEN_DEV)):
        man = H.read_manifest(directory)
        docs = man.get("documents") or man.get("documenti", {})
        for d, v in docs.items():
            toks = v["n_tokens"] if "n_tokens" in v else v["n_token"]
            entries.append((d, name, int(toks)))
    entries.sort(key=lambda x: (-x[2], x[0]))
    return entries


def check_orientation(bb, tok, doc_id: str) -> dict:
    """On the real model (bf16, GPU): verify ``q_T^T S_T`` against gated norm input on last token."""
    import torch

    from cr.model import deltanet_state as SD
    from cr.train import data as D

    ids, _ = D.tokenize_document(tok, D.read_text(doc_id))
    ids = torch.as_tensor(ids[:400].astype(np.int64))
    captured, hooks = {}, []
    for layer_idx in SD.DELTANET_LAYERS:
        mod = bb.layers[layer_idx].linear_attn

        def pre(_m, args, _kwargs, layer_idx=layer_idx, mod=mod):
            captured[layer_idx] = (
                args[0].reshape(1, -1, mod.num_v_heads, mod.head_v_dim)[0, -1].float().clone()
            )

        hooks.append(mod.norm.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        with SD.capture_q(bb) as qs, torch.no_grad():
            bb.encode(ids.unsqueeze(0).to("cuda"))
        qs = {layer_idx: v.clone() for layer_idx, v in qs.items()}
    finally:
        for h in hooks:
            h.remove()
    states, _ = SD.final_states(bb, ids, block=128)
    out = {}
    for i, layer_idx in enumerate(SD.DELTANET_LAYERS):
        o = SD.read_state(qs[layer_idx][-1], states[i].to("cuda"))
        r = captured[layer_idx].to("cuda")
        out[layer_idx] = round(float((o - r).norm() / r.norm()), 5)
    return {"relative_error_per_layer": out, "n_tokens": int(ids.numel())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shard", type=int, default=1)
    p.add_argument("--block", type=int, default=8192)
    p.add_argument("--limit-doc", type=int, default=0, help="only process the shortest N docs (smoke test)")
    p.add_argument("--check", action="store_true", help="run real-model orientation check and exit")
    a = p.parse_args(argv)
    priority = _process_priority()
    print(f"[shard {a.shard}/{a.n_shard}] process priority: {priority}", flush=True)

    import torch
    from transformers import AutoTokenizer

    import cr
    from cr.model import deltanet_state as SD
    from cr.model.backbone import Backbone
    from cr.train import data as D
    from cr.train import hidden as H

    gpu_guard("probe3_states")
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.from_copy(
        str(ROOT / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"),
        device="cuda",
        attn_impl="sdpa",
    )
    torch.cuda.set_per_process_memory_fraction(min(0.9, 0.9 / max(1, a.n_shard)))
    if a.check:
        r = check_orientation(bb, tok, "002677a923e46f67")
        print(json.dumps(r, indent=1))
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "real_model_orientation_check.json").write_text(json.dumps(r, indent=1), "utf-8")
        return 0

    state_dir = OUT / "stati"
    state_dir.mkdir(parents=True, exist_ok=True)
    entries = list_documents()
    if a.limit_doc:
        entries = entries[-a.limit_doc :]
    mine = entries[a.shard :: a.n_shard]
    print(f"[shard {a.shard}] docs assigned: {len(mine)} of {len(entries)}", flush=True)
    t_start = time.perf_counter()
    tok_done = 0
    for k, (d, split_name, n_man) in enumerate(mine):
        dest = state_dir / f"{d}.pt"
        if dest.is_file():
            continue
        hid = HIDDEN_TRAIN if split_name == "train" else HIDDEN_DEV
        text = D.read_text(d)
        ids, off = D.tokenize_document(tok, text)
        off_disk = H.read_offsets(hid, d)
        if len(ids) != n_man or off.shape != off_disk.shape or not np.array_equal(off, off_disk):
            raise SystemExit(f"{d}: tokenization mismatch against hidden cache ({len(ids)} vs {n_man})")
        states, info = SD.final_states(bb, ids, block=a.block)
        if not torch.isfinite(states).all():
            raise SystemExit(f"{d}: non-finite state")
        info.update({"doc_id": d, "split": split_name, "layers": list(SD.DELTANET_LAYERS), "block": a.block})
        tmp = dest.with_name(dest.name + ".tmp")
        torch.save({"stati": states, "info": info}, tmp)
        tmp.replace(dest)
        tok_done += n_man
        el = time.perf_counter() - t_start
        start_tok = info.get("start", info.get("inizio", 0))
        secs = info.get("seconds", info.get("secondi", 0.0))
        print(
            f"[shard {a.shard}] {k + 1}/{len(mine)} {d} {split_name} n={n_man} start={start_tok} "
            f"{secs}s ({n_man / max(secs, 1e-9):.0f} tok/s) | total {tok_done / el:.0f} tok/s",
            flush=True,
        )
        torch.cuda.empty_cache()
    print(f"[shard {a.shard}] finished in {time.perf_counter() - t_start:.0f}s, tokens {tok_done}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
