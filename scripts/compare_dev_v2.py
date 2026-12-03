"""PAIRED comparison between two systems on dev v2 (identical questions, doc bootstrap; CPU only).

Each system is a source spec ``kind:path[:extra]``:

  dump:<dump-name>[:list]        ``runs/2026-11-26-<dump-name>/candidates.jsonl`` (or legacy
                                 ``candidati.jsonl``; production RRF list, or ``head`` / ``bm25``);
                                 coverage computed via ``apply_budget`` as in ``eval_dev_v2.py``
  rag:<folder>:<system>          ``<folder>/per_question.jsonl`` from ``baseline_rag.py`` (e.g.
                                 ``runs/2026-11-26-baseline-p4dev1:chunk_rag_hybrid``)

Question set: valid in ``grande`` regime (``valide.jsonl`` with ``valid_in_bases`` /
``valida_in_basi``), single-hop, present in both systems. Metrics at 2K (and 12K): recall
(coverage >= 50%), mean coverage, share with coverage >= 90%. Difference B - A with 95% CI
(document resampling, 2000 draws, seed 0), overall and by slice (type, language, overlap tertile).

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/compare_dev_v2.py \\
      --a dump:dump-p4dev1-w32k --b rag:runs/2026-11-26-baseline-p4dev1:chunk_rag_hybrid \\
      --questions data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl \\
      --valid data/synth-v2/dev-p4-valida-dev1/valide.jsonl --out runs/2026-11-27-compare-ours-vs-hybrid
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.train import fast_eval as E  # noqa: E402
from cr.train import hidden as H  # noqa: E402

BUDGETS = {"2K": 2048, "12K": 12288}


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _lexical_overlap(q: dict) -> float:
    return float(q["lexical_overlap"] if "lexical_overlap" in q else q["sovrapposizione_lessicale"])


def _lang(q: dict) -> str | None:
    return q.get("language") or q.get("lingua")


def _from_dump(spec: str, hidden_dir: Path, questions: dict[str, dict]) -> dict[str, dict[str, float]]:
    parts = spec.split(":")
    name = parts[1]
    list_name = parts[2] if len(parts) > 2 else "rrf"
    folder = ROOT / "runs" / (name if name.startswith("20") else f"2026-11-26-{name}")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    bounds = meta["bounds"] if "bounds" in meta else meta["limiti"]
    corpus = SimpleNamespace(
        bounds=np.array(bounds, dtype=np.int64),
        offsets=[H.read_offsets(hidden_dir, d) for d in meta["doc_ids"]],
    )
    idx = {d: i for i, d in enumerate(meta["doc_ids"])}
    cand_file = folder / "candidates.jsonl"
    if not cand_file.is_file():
        cand_file = folder / "candidati.jsonl"
    out: dict[str, dict[str, float]] = {}
    for r in _read_jsonl(cand_file):
        q = questions.get(r["qid"])
        if q is None:
            continue
        win = [tuple(x[:4]) for x in r[list_name]]
        span = [tuple(q["answer_char_spans"][0])]
        out[r["qid"]] = {
            n: E.gold_coverage(E.apply_budget(win, b), corpus, idx[q["doc_id"]], span)
            for n, b in BUDGETS.items()
        }
    return out


def _from_rag(spec: str) -> dict[str, dict[str, float]]:
    _, folder, system = spec.split(":", 2)
    out = {}
    for r in _read_jsonl(Path(folder) / "per_question.jsonl"):
        if (r.get("system") or r.get("sistema")) == system:
            out[r["qid"]] = {
                n: float(r[f"coverage@{n}"] if f"coverage@{n}" in r else r[f"copertura@{n}"])
                for n in BUDGETS
            }
    return out


def _load(spec: str, hidden_dir: Path, questions: dict) -> dict[str, dict[str, float]]:
    if spec.startswith("dump:"):
        return _from_dump(spec, hidden_dir, questions)
    if spec.startswith("rag:"):
        return _from_rag(spec)
    raise SystemExit(f"unknown source: {spec}")


def _ci_diff(d: np.ndarray, doc: np.ndarray, n_boot: int = 2000, seed: int = 0):
    ud, inv = np.unique(doc, return_inverse=True)
    total = np.bincount(inv, weights=d, minlength=len(ud))
    n = np.bincount(inv, minlength=len(ud)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(ud), size=(n_boot, len(ud)))
    m = total[idx].sum(1) / n[idx].sum(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--base", default="dev-grande-0000", help="base in which question must be valid")
    p.add_argument("--hidden-dir", default=str(ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12-w32k"))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    questions = {r["qid"]: r for r in _read_jsonl(Path(a.questions))}
    valid_qids = {
        r["qid"]
        for r in _read_jsonl(Path(a.valid))
        if (r.get("valid_in_bases") or r.get("valida_in_basi") or {}).get(a.base) is True
        and r["qid"] in questions
    }
    ca = _load(a.a, Path(a.hidden_dir), questions)
    cb = _load(a.b, Path(a.hidden_dir), questions)
    qids = sorted(valid_qids & set(ca) & set(cb))
    ov = np.array([_lexical_overlap(questions[q]) for q in questions])
    t1, t2 = np.quantile(ov, [1 / 3, 2 / 3])
    slices = {
        "all": lambda q: True,
        "puntuale": lambda q: q["type"] == "puntuale",
        "tabella": lambda q: q["type"] == "tabella",
        "it": lambda q: _lang(q) == "it",
        "en": lambda q: _lang(q) == "en",
        "ov_low": lambda q: _lexical_overlap(q) <= t1,
        "ov_mid": lambda q: t1 < _lexical_overlap(q) <= t2,
        "ov_high": lambda q: _lexical_overlap(q) > t2,
    }
    metrics = {
        "recall": lambda c: float(c >= E.COVERAGE_THRESHOLD),
        "coverage": lambda c: float(c),
        "q90": lambda c: float(c >= 0.9),
    }
    print(f"A = {a.a}\nB = {a.b}\nshared valid questions: {len(qids)}  (B - A, points; 95% CI over docs)\n")
    res: dict = {"a": a.a, "b": a.b, "n": len(qids), "slices": {}}
    for slice_name, filt in slices.items():
        sel = [q for q in qids if filt(questions[q])]
        if not sel:
            continue
        doc = np.array([hash(questions[q]["doc_id"]) for q in sel])
        row = {"n": len(sel)}
        text = f"{slice_name:10s} n={len(sel):4d} "
        for b in BUDGETS:
            for m, f in metrics.items():
                if b == "12K" and m != "recall":
                    continue
                va = np.array([f(ca[q][b]) for q in sel])
                vb = np.array([f(cb[q][b]) for q in sel])
                d, lo, hi = _ci_diff(vb - va, doc)
                row[f"{m}@{b}"] = {"A": float(va.mean()), "B": float(vb.mean()), "diff": d, "lo": lo, "hi": hi}
                text += f"| {m}@{b} A {100 * va.mean():5.1f} B {100 * vb.mean():5.1f} d {100 * d:+5.1f} [{100 * lo:+5.1f};{100 * hi:+5.1f}] "
        res["slices"][slice_name] = row
        print(text)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
