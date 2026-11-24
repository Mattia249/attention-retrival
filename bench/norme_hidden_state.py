"""Norme degli hidden state sul corpus: la decisione di M0-S1-T4.

docs/fasi/M0-fondamenta.md, T4: *"Le norme degli hidden state su un campione di ~1M
token: una distribuzione con la frazione di token sotto 0,5·mediana e una tabella di
norme per ``L ∈ {8,12,16}`` (con la memoria e il tempo di codifica per 1M di token).
Il numero decide il comportamento di default di ``index.exclude`` di M2 (docs/05
§Arbitrato sulla norma)."* L'accettazione chiede anche i **percentili 50/99/99,9 per
categoria di token** (BOS/primo token del documento, ``.``, ``\\n``, punteggiatura,
stopword, altri) e la quota di token sopra il 99,9° percentile: vanno in ``norms.md``.

Arbitrato (docs/01 §Arbitrato sulla norma)::

    score(t) = max(0, ||h_t|| - 0.5 * mediana(||h||))

Uso::

    python bench/norme_hidden_state.py
    python bench/norme_hidden_state.py --tokens 200000 --layers 12 --chunk 1024

Scrive ``runs/<data>-norme-hidden-state/`` con ``REPORT.md``, ``norms.md``,
``norme.json``, ``norme_L*.npy``, ``config.yaml`` e ``meta.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

import ar  # noqa: E402
from ar.model.backbone import Backbone  # noqa: E402

A_CAPO = chr(10)
NOMI_CATEGORIA = ("primo", "punto", "newline", "punteggiatura", "stopword", "altro")
PUNTEGGIATURA = set(".,;:!?\"'()[]{}<>-–—/\\|@#&*`~")


def tokenizza(
    corpus: list[tuple[str, str]], modello: str, limite: int
) -> list[tuple[str, np.ndarray]]:
    """Tokenizza i testi (una volta sola) fino a ``limite`` token totali."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modello)
    out: list[tuple[str, np.ndarray]] = []
    totale = 0
    for doc_id, testo in corpus:
        ids = np.asarray(tok(testo, add_special_tokens=False).input_ids, dtype=np.int32)
        if limite and totale + ids.size > limite:
            ids = ids[: max(0, limite - totale)]
        if ids.size:
            out.append((doc_id, ids))
            totale += int(ids.size)
        if limite and totale >= limite:
            break
    return out


def categorie_dei_token(
    ids: np.ndarray, tokenizer, inizi_documento: set[int], stopwords: set[str]
) -> np.ndarray:
    """Categoria di ogni token: primo, punto, newline, punteggiatura, stopword, altro.

    Il modello non ha un token BOS: la categoria ``primo`` copre il primo token di ogni
    documento (e` il token che svolge quel ruolo nella sequenza di Qwen3.5).
    """
    codici = np.zeros(ids.size, dtype=np.uint8)
    cache: dict[int, str] = {}

    def testo_del(tok_id: int) -> str:
        if tok_id not in cache:
            cache[tok_id] = tokenizer.convert_ids_to_tokens([tok_id])[0]
        return cache[tok_id]

    for i, tok_id in enumerate(ids.tolist()):
        if i in inizi_documento:
            codici[i] = 0
            continue
        s = testo_del(int(tok_id)).replace("Ġ", " ").strip()
        if s == ".":
            codici[i] = 1
        elif A_CAPO in s or s == "âĊ":
            codici[i] = 2
        elif s and all(ch in PUNTEGGIATURA for ch in s):
            codici[i] = 3
        elif s.lower() in stopwords:
            codici[i] = 4
        else:
            codici[i] = 5
    return codici


def stopwords_italiane() -> set[str]:
    try:
        import bm25s

        return set(bm25s.tokenization.STOPWORDS_ITALIAN)
    except Exception:
        return set()


def statistiche(norme: np.ndarray, tempo_s: float, token: int) -> dict:
    """Distribuzione complessiva: e` qui` che si decide l'esclusione dei token."""
    mediana = float(np.median(norme))
    return {
        "token": token,
        "secondi_codifica": round(tempo_s, 1),
        "token_al_secondo": round(token / max(1e-9, tempo_s)),
        "media": round(float(norme.mean()), 3),
        "mediana": round(mediana, 3),
        "min": round(float(norme.min()), 3),
        "max": round(float(norme.max()), 3),
        "deviazione": round(float(norme.std()), 3),
        "p05": round(float(np.percentile(norme, 5)), 3),
        "p25": round(float(np.percentile(norme, 25)), 3),
        "p50": round(mediana, 3),
        "p75": round(float(np.percentile(norme, 75)), 3),
        "p95": round(float(np.percentile(norme, 95)), 3),
        "p99": round(float(np.percentile(norme, 99)), 3),
        "p99_9": round(float(np.percentile(norme, 99.9)), 3),
        "sotto_mezza_mediana": round(float(np.mean(norme < 0.5 * mediana)), 5),
        "sotto_mediana": round(float(np.mean(norme < mediana)), 4),
        "token_sopravvissuti_all_arbitrato": int(np.sum(norme >= 0.5 * mediana)),
    }


def statistiche_per_categoria(norme: np.ndarray, codici: np.ndarray) -> dict:
    """Percentili 50/99/99,9 per categoria + quota sopra il 99,9° percentile globale."""
    soglia = float(np.percentile(norme, 99.9))
    sopra = norme >= soglia
    out = {
        "soglia_99_9": round(soglia, 3),
        "sopra_99_9_percentile": round(float(np.mean(sopra)), 5),
        "per_categoria": {},
    }
    for i, nome in enumerate(NOMI_CATEGORIA):
        selezione = norme[codici == i]
        if selezione.size == 0:
            continue
        out["per_categoria"][nome] = {
            "token": int(selezione.size),
            "quota": round(float(selezione.size) / max(1, norme.size), 4),
            "p50": round(float(np.percentile(selezione, 50)), 3),
            "p99": round(float(np.percentile(selezione, 99)), 3),
            "p99_9": round(float(np.percentile(selezione, 99.9)), 3),
            "sopra_il_99_9_globale": int(np.sum(selezione >= soglia)),
        }
    return out


def norme_per_layer(
    cfg_backbone, pezzi: list[tuple[str, np.ndarray]], layer: int, chunk: int, device: str
) -> tuple[np.ndarray, float]:
    """Norma L2 di ogni token, codificando con il backbone troncato a ``layer``."""
    import torch

    destinazione = None if device == "cpu" else device
    backbone = Backbone(dataclasses.replace(cfg_backbone, layer=layer), device=destinazione)
    norme: list[np.ndarray] = []
    t0 = time.perf_counter()
    senza_grad = getattr(torch, "inference_mode", torch.no_grad)
    for _doc_id, ids in pezzi:
        for i in range(0, ids.size, chunk):
            x = torch.as_tensor(ids[i : i + chunk][None, :], dtype=torch.long, device=device)
            with senza_grad():
                h = backbone.encode(x)  # [1, T, hidden]
            norme.append(h[0].float().norm(dim=-1).cpu().numpy().astype(np.float32))
    secondi = time.perf_counter() - t0
    print(f"  L={layer}: {sum(v.size for v in norme):,} token in {secondi:.1f} s")
    backbone.model.to("meta")
    del backbone
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(norme), secondi


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--estrazioni",
        default=str(ROOT / "data" / "extracted"),
        help="cartella con <doc_id>/text.txt",
    )
    p.add_argument("--tokens", type=int, default=1_000_000, help="limite del campione (0 = tutto)")
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--layers", default="8,12,16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from ar.gpu_guard import rifiuta_se_strata

    rifiuta_se_strata("norme_hidden_state.py")  # Strata: niente job GPU in parallelo

    cartella = Path(a.estrazioni)
    testi = [
        (sotto.name, (sotto / "text.txt").read_text("utf-8"))
        for sotto in sorted(cartella.iterdir())
        if (sotto / "text.txt").is_file()
    ]
    if not testi:
        print(
            f"nessun text.txt in {cartella}: esegui prima scripts/extract_corpus.py",
            file=sys.stderr,
        )
        return 2

    import torch

    device = a.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    cfg = ar.config.load(ROOT / "configs", verbose=False)
    da_backbone = dataclasses.replace(cfg.backbone, dtype=a.dtype)

    sys.path.insert(0, str(ROOT / "scripts"))
    import new_run

    run_dir = new_run.create_run(
        "norme-hidden-state", config_dir=ROOT / "configs", runs_dir=a.runs_dir
    )

    t0 = time.perf_counter()
    pezzi = tokenizza(testi, cfg.backbone.model, a.tokens)
    n_token = sum(int(ids.size) for _d, ids in pezzi)
    print(
        f"campione: {len(pezzi)} documenti, {n_token:,} token in "
        f"{time.perf_counter() - t0:.1f} s"
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone.model)
    ids_allineati = np.concatenate([ids for _d, ids in pezzi]).astype(np.int32)
    inizi: set[int] = set()
    scansione = 0
    for _d, ids in pezzi:
        inizi.add(scansione)
        scansione += int(ids.size)
    codici = categorie_dei_token(ids_allineati, tokenizer, inizi, stopwords_italiane())

    layer_list = [int(x) for x in a.layers.split(",")]
    risultati: dict[str, dict] = {}
    for layer in layer_list:
        norme, secondi = norme_per_layer(da_backbone, pezzi, layer, a.chunk, device)
        r = statistiche(norme, secondi, int(norme.size))
        r["categorie"] = statistiche_per_categoria(norme, codici)
        risultati[f"L{layer}"] = r
        np.save(run_dir / f"norme_L{layer}.npy", norme)

    tempi = {}
    for layer in layer_list:
        bb = Backbone(
            dataclasses.replace(da_backbone, layer=layer),
            device=None if device == "cpu" else device,
        )
        ck = {n: bb.throughput(n, device=device, reps=2) for n in sorted({a.chunk, 8192})}
        tempi[f"L{layer}"] = {
            str(n): {
                "token_al_secondo": r["token_s"],
                "secondi_per_1m_token": round(1_000_000 / max(1.0, r["token_s"]), 1),
                "picco_gib": round(r.get("picco_MiB", 0) / 1024, 2),
            }
            for n, r in ck.items()
        }
        bb.model.to("meta")
        del bb
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    (run_dir / "norme.json").write_text(
        json.dumps(
            {
                "campione_token": n_token,
                "documenti": len(pezzi),
                "per_layer": risultati,
                "throughput": tempi,
            },
            indent=2,
            ensure_ascii=False,
        )
        + A_CAPO,
        encoding="utf-8",
    )

    L_scelto = f"L{cfg.backbone.layer}"
    sotto = risultati.get(L_scelto, {}).get("sotto_mezza_mediana", 0.0)
    decisione = (
        "l'esclusione conviene solo alle query (sotto mezza mediana c'e` meno del 10% "
        "dei token del corpus)"
        if sotto < 0.10
        else "l'esclusione porta giovamento anche al corpus: si escludono i token sotto "
        "0,5·mediana"
    )

    tabella = [
        "| L | mediana | media | p5 | p25 | p75 | p95 | min | max | < mezza med | < med |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for chiave, r in risultati.items():
        tabella.append(
            f"| {chiave} | {r['mediana']} | {r['media']} | {r['p05']} | {r['p25']} "
            f"| {r['p75']} | {r['p95']} | {r['min']} | {r['max']} "
            f"| **{r['sotto_mezza_mediana'] * 100:.1f}%** | {r['sotto_mediana'] * 100:.1f}% |"
        )

    tempi_righe = [
        f"| {chiave} | {n} | {r['token_al_secondo']} | {r['secondi_per_1m_token']} "
        f"| {r['picco_gib']} |"
        for chiave, v in tempi.items()
        for n, r in v.items()
    ]

    (run_dir / "REPORT.md").write_text(
        A_CAPO.join(
            [
                "# Norme degli hidden state (M0-S1-T4)",
                "",
                f"- comando: `python bench/norme_hidden_state.py --tokens {a.tokens} "
                f"--chunk {a.chunk} --layers {a.layers}`",
                f"- modello: `{cfg.backbone.model}` | estrazioni: `{a.estrazioni}` "
                f"| device: {device} | dtype: {a.dtype}",
                f"- campione reale: **{n_token:,} token** su {len(pezzi)} documenti (target: ~1M)",
                f"- commit `{new_run.git_commit(ROOT)}`",
                "",
                "## Distribuzione delle norme per L",
                "",
            ]
            + tabella
            + [
                "",
                "Le categorie (primo token, punto, newline, punteggiatura, stopword, altri)",
                "con i percentili 50/99/99,9 stanno in `norms.md`, con la quota di token",
                "sopra il 99,9° percentile e le categorie colpite.",
                "",
                "## Cosa decide",
                "",
                f"Con L = {cfg.backbone.layer} i token sotto mezza mediana sono il "
                f"**{sotto * 100:.1f}%** → **{decisione}** "
                "(docs/05 §Arbitrato sulla norma, default di `index.exclude` in M2).",
                "",
                "## Tempi di codifica per 1M di token",
                "",
                "| L | chunk | token/s | secondi per 1M | picco GiB |",
                "| --- | --- | --- | --- | --- |",
            ]
            + tempi_righe
            + [
                "",
                "I file `norme_L*.npy` contengono la norma di ogni token del campione: la",
                "distribuzione si ricostruisce da li`, senza ricodificare.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    categoria_righe = [
        "| L | categoria | token | quota | p50 | p99 | p99,9 | sopra il 99,9 globale |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for chiave, r in risultati.items():
        for nome, c in r["categorie"]["per_categoria"].items():
            categoria_righe.append(
                f"| {chiave} | {nome} | {c['token']:,} | {c['quota'] * 100:.1f}% | {c['p50']} "
                f"| {c['p99']} | {c['p99_9']} | {c['sopra_il_99_9_globale']:,} |"
            )
    sopra_righe = [
        f"- {chiave}: soglia {r['categorie']['soglia_99_9']}, "
        f"{r['categorie']['sopra_99_9_percentile'] * 100:.3f}% dei token sopra; categorie: "
        + ", ".join(
            f"{nome} ({c['sopra_il_99_9_globale']:,})"
            for nome, c in r["categorie"]["per_categoria"].items()
            if c["sopra_il_99_9_globale"]
        )
        for chiave, r in risultati.items()
    ]
    (run_dir / "norms.md").write_text(
        A_CAPO.join(
            [
                "# Norme per categoria di token (M0-S1-T4)",
                "",
                f"- campione: {n_token:,} token, {len(pezzi)} documenti, layer {a.layers}",
                "- il modello non ha un token BOS: la categoria `primo` e` il primo token",
                "  del documento, cioe` il token che svolge quel ruolo nella sequenza",
                "- percentili 50/99/99,9 per categoria e layer (criterio di accettazione)",
                "",
            ]
            + categoria_righe
            + ["", "## Sopra il 99,9° percentile", ""]
            + sopra_righe
            + ["", "Il default di `index.exclude` per M2 e` deciso in REPORT.md.", ""]
        ),
        encoding="utf-8",
    )

    print(f"report: {run_dir / 'REPORT.md'} | {run_dir / 'norms.md'}")
    for chiave, r in risultati.items():
        print(
            f"{chiave}: mediana {r['mediana']}, < mezza mediana "
            f"{r['sotto_mezza_mediana'] * 100:.1f}%, sopra 99,9 "
            f"{r['categorie']['sopra_99_9_percentile'] * 100:.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
