"""Bootstrap ready-to-use ColBERT & optional Reranker checkpoints from Git-tracked LoRA adapters.

Because merged safetensors & ONNX weights exceed GitHub's 100 MB file limit (~300 MB - 1.2 GB),
the repository tracks only the exact LoRA adapters in ``models/adapters/`` (~54 MB total) and
this script deterministically reconstructs the exact WiSE-FT merged checkpoints + ONNX INT8 CPU
models into ``models/built/``:
  - ``models/built/colbert/``  (mLateOn + adapter_ep2 WiSE-FT alpha=0.75 + model_int8.onnx)
  - ``models/built/reranker/`` (Horizon-Labs/multilingual-reranker-small + adapter_ep2 alpha=1.0 + model_int8.onnx)

Usage:
    python scripts/setup_models.py                  # build both colbert + reranker
    python scripts/setup_models.py --only colbert   # build Stage-1 ColBERT only (no reranker)
    python scripts/setup_models.py --offline        # use only local HuggingFace cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

ADAPTERS_DIR = RADICE / "models" / "adapters"
BUILT_DIR = RADICE / "models" / "built"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_adapter(path: Path, expected_sha: str | None) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing LoRA adapter: {path}")
    if expected_sha:
        got = _sha256(path)
        if got != expected_sha:
            raise ValueError(f"Checksum mismatch for {path.name}: got {got}, expected {expected_sha}")


def build_colbert_model(
    manifest: dict,
    *,
    out_dir: Path,
    force: bool = False,
    local_files_only: bool = False,
    reuse_existing_dir: Path | None = None,
) -> Path:
    """Materialize the WiSE-FT merged ColBERT checkpoint + ONNX INT8 model."""
    if not force and (out_dir / "model_int8.onnx").is_file() and (out_dir / "model.safetensors").is_file():
        print(f"[colbert] Already ready at {out_dir}", flush=True)
        return out_dir

    spec = manifest["colbert"]
    ad_path = ADAPTERS_DIR / spec["adapter_file"]
    _verify_adapter(ad_path, spec.get("sha256"))

    # Fast local copy if an already-verified winner_ckpt exists on this machine
    if (
        not force
        and reuse_existing_dir is not None
        and (reuse_existing_dir / "model_int8.onnx").is_file()
        and (reuse_existing_dir / "model.safetensors").is_file()
    ):
        print(f"[colbert] Copying pre-built verified checkpoint from {reuse_existing_dir} -> {out_dir}", flush=True)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.copytree(
            reuse_existing_dir,
            out_dir,
            ignore=shutil.ignore_patterns("model.onnx"),
        )
        return out_dir

    from ar.train.colbert_distill import export_wise_ft_checkpoint

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[colbert] Merging {spec['base_model']} + {ad_path.name} (WiSE-FT alpha={spec['wise_ft_alpha']})...",
        flush=True,
    )
    # Download base model into HF cache if online (export_wise_ft_checkpoint reads from local cache)
    if not local_files_only:
        from huggingface_hub import snapshot_download

        snapshot_download(spec["base_model"])

    export_wise_ft_checkpoint(
        ad_path,
        out_dir,
        wise_alpha=float(spec["wise_ft_alpha"]),
        base_model=spec["base_model"],
    )
    print("[colbert] Exporting ONNX fp32 + dynamic INT8 for CPU serving...", flush=True)
    export_script = out_dir / "export_onnx.py"
    if not export_script.is_file():
        raise FileNotFoundError(f"Missing {export_script}")
    for cmd_name in ("export", "quantize"):
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            str(export_script),
            cmd_name,
            "--model-id",
            str(out_dir),
            "--out-dir",
            str(out_dir),
            "--max-words",
            "400",
        ]
        subprocess.run(cmd, check=True)
    # Clean up redundant 1.2GB fp32 model.onnx once model_int8.onnx is verified (saves disk space!)
    fp32_onnx = out_dir / "model.onnx"
    if fp32_onnx.is_file() and (out_dir / "model_int8.onnx").is_file():
        fp32_onnx.unlink()
    print(f"[colbert] Ready at {out_dir}", flush=True)
    return out_dir


def build_reranker_model(
    manifest: dict,
    *,
    out_dir: Path,
    force: bool = False,
    local_files_only: bool = False,
    reuse_existing_dir: Path | None = None,
) -> Path:
    """Materialize the WiSE-FT merged opt-in multilingual reranker + ONNX INT8 model."""
    if not force and (out_dir / "model_int8.onnx").is_file() and (out_dir / "model.safetensors").is_file():
        print(f"[reranker] Already ready at {out_dir}", flush=True)
        return out_dir

    spec = manifest["reranker"]
    ad_path = ADAPTERS_DIR / spec["adapter_file"]
    _verify_adapter(ad_path, spec.get("sha256"))

    if (
        not force
        and reuse_existing_dir is not None
        and (reuse_existing_dir / "model_int8.onnx").is_file()
        and (reuse_existing_dir / "model.safetensors").is_file()
    ):
        print(f"[reranker] Copying pre-built verified checkpoint from {reuse_existing_dir} -> {out_dir}", flush=True)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.copytree(
            reuse_existing_dir,
            out_dir,
            ignore=shutil.ignore_patterns("model.onnx"),
        )
        return out_dir

    from ar.train.reranker_distill import export_reranker_onnx_int8, export_wise_ft_reranker

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[reranker] Merging {spec['base_model']} + {ad_path.name} (WiSE-FT alpha={spec['wise_ft_alpha']})...",
        flush=True,
    )
    export_wise_ft_reranker(
        base_model_name=spec["base_model"],
        adapter_path=ad_path,
        alpha=float(spec["wise_ft_alpha"]),
        out_dir=out_dir,
        local_files_only=local_files_only,
    )
    print("[reranker] Exporting ONNX fp32 + dynamic INT8 for CPU serving...", flush=True)
    fp32_p, _, metrics = export_reranker_onnx_int8(out_dir, per_channel=True)
    if fp32_p.is_file():
        fp32_p.unlink()
    print(f"[reranker] Ready at {out_dir} | ONNX check: {json.dumps(metrics)}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=["all", "colbert", "reranker"], default="all")
    p.add_argument("--out-dir", type=Path, default=BUILT_DIR)
    p.add_argument("--force", action="store_true", help="Rebuild even if models/built/* already exist")
    p.add_argument("--offline", action="store_true", help="Use local HuggingFace cache only")
    p.add_argument("--no-reuse-runs", action="store_true", help="Always rebuild fresh from adapters/")
    args = p.parse_args(argv)

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    manifest_p = ADAPTERS_DIR / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing adapters manifest: {manifest_p}")
    manifest = json.loads(manifest_p.read_text("utf-8"))

    reuse_col = None if args.no_reuse_runs else (RADICE / "runs" / "2026-11-29-train-definitivo" / "winner_ckpt")
    reuse_rr = None if args.no_reuse_runs else (RADICE / "runs" / "2026-11-30-train-reranker-cpu" / "winner_reranker_ckpt")

    if args.only in ("all", "colbert"):
        build_colbert_model(
            manifest,
            out_dir=args.out_dir / "colbert",
            force=args.force,
            local_files_only=args.offline,
            reuse_existing_dir=reuse_col,
        )
    if args.only in ("all", "reranker"):
        build_reranker_model(
            manifest,
            out_dir=args.out_dir / "reranker",
            force=args.force,
            local_files_only=args.offline,
            reuse_existing_dir=reuse_rr,
        )
    print("\n[setup_models] All requested models are ready!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
