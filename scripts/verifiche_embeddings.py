#!/usr/bin/env python
"""V10, V11, V12: baseline di embedding (docs/fasi/M0-fondamenta.md).

- **V10** jina-embeddings-v3: late chunking su un documento da 6K token, un vettore
  per blocco, contesto di 8.192 token, adapter `retrieval.passage`, licenza annotata.
- **V11** PyLate con GTE-ModernColBERT: indicizzazione e ricerca su 100 chunk.
- **V12** Qwen3-Embedding-0.6B e Qwen3-Reranker-0.6B: prompt e istruzioni corretti;
  ricerca e rerank su 100 chunk, con un esempio noto in cima.

Le fixture vengono da ``scripts/prepara_coda.py`` (blocchi reali del corpus): 100
chunk, un documento da ~6K token con gli intervalli dei blocchi, query con il blocco
atteso. I pesi si prefetchano li`, cosi` nella finestra GPU si calcola e basta.

Uso::

    python scripts/verifiche_embeddings.py --device cuda
    python scripts/verifiche_embeddings.py --solo v11 --device cpu
    python scripts/verifiche_embeddings.py --min-free-gib 6

Scrive ``runs/<data>-embeddings/`` (``REPORT.md``, ``embeddings.json``) e aggiunge le
sezioni V10/V11/V12 a ``runs/<data>-verifiche/REPORT.md``. Esce **3** se la GPU non e`
libera a sufficienza.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

FIXTURE = ROOT / "data" / "fixtures"
TASK_V10 = "retrieval.passage"
MARCATORE = {"V10": "<!-- verifiche-v10 -->", "V11": "<!-- verifiche-v11 -->", "V12": "<!-- verifiche-v12 -->"}
JINA = "jinaai/jina-embeddings-v3"
GTE = "lightonai/GTE-ModernColBERT-v1"
QWEN_EMB = "Qwen/Qwen3-Embedding-0.6B"
QWEN_RERANK = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"


def fixture() -> tuple[list[dict], dict, list[dict]]:
    chunk = [json.loads(r) for r in (FIXTURE / "chunk100.jsonl").read_text("utf-8").splitlines() if r]
    doc6k = json.loads((FIXTURE / "doc6k.json").read_text("utf-8"))
    query = [json.loads(r) for r in (FIXTURE / "query.jsonl").read_text("utf-8").splitlines() if r]
    return chunk, doc6k, query


def licenze() -> dict:
    """Licenze dei modelli, lette dal record di ``prepara_coda`` (V10: licenza annotata)."""
    out: dict[str, dict] = {}
    for cartella in sorted((ROOT / "runs").glob("*-prepara-coda"), reverse=True):
        piano = cartella / "piano.json"
        if piano.is_file():
            for r in json.loads(piano.read_text("utf-8")).get("pesi", []):
                if "modello" in r:
                    out[r["modello"]] = {
                        "licenza": r.get("licenza"),
                        "licenze_tag": r.get("licenze_tag"),
                        "gated": r.get("gated"),
                        "gib": r.get("gib"),
                    }
            break
    return out


def v10(dispositivo: str, dtype: str) -> dict:
    """Late chunking di jina-embeddings-v3: un vettore per blocco del documento 6K."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    _chunk, doc6k, query = fixture()
    record = {
        "verifica": "V10",
        "titolo": "jina-embeddings-v3: late chunking, adapter, contesto, licenza",
        "modello": JINA,
        "documento": {
            "doc_id": doc6k["doc_id"],
            "token": doc6k["token"],
            "blocchi": len(doc6k["blocchi"]),
        },
        "licenza": licenze().get(JINA, {}),
        "task_usato": "retrieval.passage",
    }
    tok = AutoTokenizer.from_pretrained(JINA, trust_remote_code=True)
    carico = None
    for extra in _varianti_dtype(torch):
        try:
            carico = AutoModel.from_pretrained(JINA, trust_remote_code=True, **extra)
            record["dtype_caricamento"] = {k: str(v) for k, v in extra.items()}
            break
        except (TypeError, ValueError) as e:
            record[f"caricamento_{list(extra)[0] if extra else 'default'}"] = str(e)[:80]
    model = carico.to(dispositivo)
    model.eval()
    record["contesto_massimo"] = int(
        getattr(model.config, "max_position_embeddings", 0)
        or getattr(tok, "model_max_length", 0)
        or 0
    )
    record["contesto_richiesto"] = 8192
    adattamenti = list(getattr(model, "_lora_adaptations", []) or [])
    record["adapter"] = adattamenti
    record["adapter_usato"] = TASK_V10 if TASK_V10 in adattamenti else None
    prefisso = (getattr(model, "_task_instructions", {}) or {}).get(TASK_V10, "")
    record["prefisso_istruzione"] = prefisso

    def codifica(frasi, task, modello=model):
        return modello.encode(frasi, task=task, convert_to_numpy=True, batch_size=1)

    # prova che l'adapter e` davvero applicato: stessa frase con e senza task -> vettori diversi
    prova = "Pluto is a dwarf planet in the Kuiper belt."
    con, senza = codifica([prova], TASK_V10)[0], codifica([prova], None)[0]
    record["adapter_cos_con_vs_senza"] = round(float(np.dot(con, senza)), 4)
    record["adapter_applicato"] = record["adapter_cos_con_vs_senza"] < 0.999

    # late chunking: token embedding del documento intero (con adapter e prefisso di task,
    # PRIMA del pooling), poi media dei token di ciascun blocco; i blocchi si trovano per
    # caratteri (i token_start/end della fixture sono token Qwen, non XLM-R)
    testo = doc6k["testo"]
    enc = tok(prefisso + testo, return_offsets_mapping=True, add_special_tokens=True)
    offset = np.asarray(enc["offset_mapping"])
    record["token_jina"] = int(len(offset))
    record["entro_contesto_8192"] = bool(len(offset) <= 8192)
    # `encode(output_value="token_embeddings")` non e` implementato nel remote code di jina
    # (NotImplementedError): si rifa` a mano il forward di `encode`, con adapter_mask
    ingresso = tok(
        prefisso + testo, return_tensors="pt", truncation=True, max_length=8192
    ).to(dispositivo)
    mask = torch.full(
        (1,), model._adaptation_map[TASK_V10], dtype=torch.int32, device=dispositivo
    )
    with torch.inference_mode():
        token_emb = model(**ingresso, adapter_mask=mask)[0][0].float().cpu().numpy()
    record["token_embedding_forma"] = list(token_emb.shape)
    record["token_embedding_allineati"] = bool(token_emb.shape[0] == len(offset))
    vettori, non_trovati, pos = [], 0, 0
    for b in doc6k["blocchi"]:
        inizio = testo.find(b["text"], pos)
        if inizio < 0:
            inizio = testo.find(b["text"])
        if inizio < 0:
            non_trovati += 1
            vettori.append(np.zeros(token_emb.shape[1], dtype="float32"))
            continue
        pos = inizio + len(b["text"])
        a, z = inizio + len(prefisso), inizio + len(prefisso) + len(b["text"])
        # token con almeno un carattere nel blocco (i token speciali hanno offset 0,0)
        dentro = (offset[:, 1] > a) & (offset[:, 0] < z) & (offset[:, 1] > offset[:, 0])
        vettori.append(token_emb[: len(offset)][dentro].mean(axis=0) if dentro.any() else
                       np.zeros(token_emb.shape[1], dtype="float32"))
    record["blocchi_non_trovati"] = non_trovati
    record["codifica_usata"] = (
        "late chunking: forward del documento intero con adapter retrieval.passage "
        "(adapter_mask) e prefisso di task, PRIMA del pooling, + media dei token per "
        "blocco (span per caratteri)"
    )
    vettori = [np.asarray(v, dtype="float32") for v in vettori]
    n_blocchi = len(doc6k["blocchi"])
    record["n_vettori"] = len(vettori)
    record["blocchi"] = n_blocchi
    record["vettori_per_blocco"] = len(vettori) == n_blocchi and non_trovati == 0
    record["dimensione"] = list(vettori[0].shape) if vettori else None
    mat = np.stack(vettori)
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    simile = mat @ mat.T
    n = simile.shape[0]
    record["similarita_media_blocchi"] = round(
        float((simile.sum() - np.trace(simile)) / max(1, n * n - n)), 4
    )

    # controllo di recupero: la query (adapter retrieval.query) deve trovare il blocco atteso
    ids_blocchi = [b["block_id"] for b in doc6k["blocchi"]]
    rangi = []
    for q in query:
        if q.get("doc_id") != doc6k["doc_id"] or q.get("block_id") not in ids_blocchi:
            continue
        v = codifica([q["query"]], "retrieval.query")[0]
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        ordine = np.argsort(-(mat @ v))
        rangi.append(int(list(ids_blocchi[i] for i in ordine).index(q["block_id"])))
    record["query_valutate"] = len(rangi)
    record["rango_blocco_atteso"] = rangi
    record["atteso_in_top3"] = sum(r < 3 for r in rangi)
    record["token_query"] = len(tok(query[0]["query"]).input_ids)
    record["contesto_ok"] = record["contesto_massimo"] >= 8192
    record["stato"] = (
        "CHIUSA"
        if record["vettori_per_blocco"]
        and record["contesto_ok"]
        and record["adapter_applicato"]
        and record["token_embedding_allineati"]
        and record["entro_contesto_8192"]
        else "APERTA"
    )
    record["esito"] = (
        f"late chunking su {doc6k['token']:,} token: {len(vettori)} vettori per {n_blocchi} "
        f"blocchi ({record['codifica_usata']}); contesto {record['contesto_massimo']} token "
        f"(richiesti 8.192: {record['contesto_ok']}); licenza "
        f"{record['licenza'].get('licenza')}; adapter {record['adapter_usato']} applicato: "
        f"{record['adapter_applicato']} (cos con/senza {record['adapter_cos_con_vs_senza']}); "
        f"query con blocco atteso in top-3: {record['atteso_in_top3']}/{record['query_valutate']}"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def _varianti_dtype(torch) -> list[dict]:
    """transformers 5 usa `dtype`; i repo remoti vecchi chiedono `torch_dtype` (V10)."""
    fp16 = getattr(torch, "float16", torch.float32)
    return [{"dtype": fp16}, {"torch_dtype": fp16}, {}]


def _maxsim(q_mat, p_mat) -> float:
    """ColBERT MaxSim: somma, per ogni token della query, del max prodotto scalare."""
    import torch

    def cpu(x):
        return x.cpu() if hasattr(x, "cpu") else x

    q = torch.as_tensor(cpu(q_mat), dtype=torch.float32)
    p = torch.as_tensor(cpu(p_mat), dtype=torch.float32)
    if q.dim() == 3:
        q = q[0]
    if p.dim() == 3:
        p = p[0]
    return float((q @ p.T).max(dim=1).values.sum())


def v11(dispositivo: str) -> dict:
    """PyLate + GTE-ModernColBERT su 100 chunk: indicizzazione e ricerca."""
    import numpy as np
    import torch
    from pylate import models as pylate_models

    chunk, _doc6k, query = fixture()
    record = {
        "verifica": "V11",
        "titolo": "PyLate con GTE-ModernColBERT",
        "modello": GTE,
        "licenze": {GTE: licenze().get(GTE, {})},
    }
    t0 = time.perf_counter()
    modello = None
    for extra in _varianti_dtype(torch):
        try:
            modello = pylate_models.ColBERT(
                GTE, device=dispositivo, model_kwargs={**extra} if extra else None
            )
            record["dtype_caricamento"] = {k: str(v) for k, v in extra.items()}
            break
        except (TypeError, ValueError) as e:
            record[f"caricamento_{list(extra)[0] if extra else 'default'}"] = str(e)[:80]
    testi = [c["text"] for c in chunk]
    rappresentazioni = modello.encode(
        testi, is_query=False, batch_size=16, convert_to_numpy=False, output_value="token_embeddings"
    )
    domande = modello.encode(
        [q["query"] for q in query],
        is_query=True,
        batch_size=16,
        convert_to_numpy=False,
        output_value="token_embeddings",
    )
    secondi = round(time.perf_counter() - t0, 1)

    punteggi = [_maxsim(domande[0], r) for r in rappresentazioni]
    punteggio_via = "maxsim manuale (prodotto scalare token-wise)"
    record["top3_query0"] = [
        [chunk[i]["doc_id"], chunk[i]["block_id"]] for i in np.argsort(punteggi)[::-1][:3]
    ]
    record["chunk_indicizzati"] = len(rappresentazioni)
    record["api_pylate"] = (
        "pylate 1.6 espone pylate.models.ColBERT/Dense e .encode(is_query=...); "
        ".score non c'e`: MaxSim calcolato a mano"
    )

    colpi = []
    for i, q in enumerate(query[:5]):
        punteggi_q = [_maxsim(domande[i], r) for r in rappresentazioni]
        top = int(np.argmax(punteggi_q))
        colpi.append(
            {
                "query": q["query"][:60],
                "atteso": [q["doc_id"], q["block_id"]],
                "ottenuto": [chunk[top]["doc_id"], chunk[top]["block_id"]],
                "in_cima": (chunk[top]["doc_id"], chunk[top]["block_id"])
                == (q["doc_id"], q["block_id"]),
                "punteggio": round(float(punteggi_q[top]), 3),
            }
        )
    record.update(
        {
            "chunk_indicizzati": len(rappresentazioni),
            "query": len(domande),
            "secondi": secondi,
            "punteggio_via": punteggio_via,
            "dimensione_token": list(rappresentazioni[0].shape),
            "colpi": colpi,
            "in_cima": sum(1 for c in colpi if c["in_cima"]),
            "nota": (
                "ricerca MaxSim in memoria sui 100 chunk; l'indice vero (PLAID) chiede "
                "pylate-custard, che e` lavoro di M2"
            ),
            "stato": "CHIUSA" if len(rappresentazioni) >= 100 and any(c["in_cima"] for c in colpi) else "APERTA",
        }
    )
    record["esito"] = (
        f"{len(rappresentazioni)} chunk indicizzati in {secondi} s; ricerca MaxSim "
        f"({punteggio_via}); esempio noto in cima a {record['in_cima']}/{len(colpi)} query"
    )
    del modello
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def v12(dispositivo: str, dtype: str) -> dict:
    """Qwen3-Embedding + Qwen3-Reranker: prompt documentati, ricerca + rerank su 100 chunk."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    chunk, _doc6k, query = fixture()
    q0 = query[0]
    record = {
        "verifica": "V12",
        "titolo": "Qwen3-Embedding-0.6B e Qwen3-Reranker-0.6B: prompt, ricerca, rerank",
        "modelli": [QWEN_EMB, QWEN_RERANK],
        "licenze": {m: licenze().get(m, {}) for m in (QWEN_EMB, QWEN_RERANK)},
        "chunk_esaminati": len(chunk),
    }

    tok_emb = AutoTokenizer.from_pretrained(QWEN_EMB)
    tok_emb.padding_side = "left"
    for extra in _varianti_dtype(torch):
        try:
            emb = AutoModel.from_pretrained(QWEN_EMB, **extra).to(dispositivo)
            record["dtype_embedding"] = {k: str(v) for k, v in extra.items()}
            break
        except (TypeError, ValueError) as e:
            record[f"caricamento_emb_{list(extra)[0] if extra else 'default'}"] = str(e)[:80]
    emb.eval()

    def ultima_parete(occulto, maschera):
        invertita = maschera.flip(1)
        scarto = torch.argmax(invertita, dim=1)
        indici = maschera.size(1) - 1 - scarto
        return occulto[torch.arange(occulto.shape[0], device=occulto.device), indici]

    def codifica(testi: list[str], come_query: bool):
        if come_query:
            testi = [f"Instruct: {INSTRUCT}\nQuery: {t}" for t in testi]
        dati = tok_emb(
            testi, padding=True, truncation=True, max_length=8192, return_tensors="pt"
        ).to(dispositivo)
        with torch.no_grad():
            occulto = emb(**dati, output_hidden_states=True)
        v = ultima_parete(occulto.last_hidden_state, dati["attention_mask"])
        return torch.nn.functional.normalize(v, dim=-1)

    p_query = codifica([q0["query"]], True)
    p_passi = codifica([c["text"] for c in chunk], False)
    similarita = (p_passi @ p_query.T).squeeze(1).float().cpu().tolist()
    classifica = np.argsort(similarita)[::-1].tolist()
    posizione_attesa = next(
        (
            i
            for i, idx in enumerate(classifica)
            if (chunk[idx]["doc_id"], chunk[idx]["block_id"]) == (q0["doc_id"], q0["block_id"])
        ),
        None,
    )
    top_k = [chunk[i] for i in classifica[:10]]

    tok_r = AutoTokenizer.from_pretrained(QWEN_RERANK)
    for extra in _varianti_dtype(torch):
        try:
            rr = AutoModelForCausalLM.from_pretrained(QWEN_RERANK, **extra).to(dispositivo)
            record["dtype_reranker"] = {k: str(v) for k, v in extra.items()}
            break
        except (TypeError, ValueError) as e:
            record[f"caricamento_rerank_{list(extra)[0] if extra else 'default'}"] = str(e)[:80]
    rr.eval()
    id_yes = tok_r.convert_tokens_to_ids("yes")
    id_no = tok_r.convert_tokens_to_ids("no")

    def punteggio_rerank(testo: str) -> float:
        corpo = f"Instruct: {INSTRUCT}\nQuery: {q0['query']}\nPassage: {testo}"
        messaggio = f"<|im_start|>user\n{corpo}<|im_end|>\n<|im_start|>assistant\n"
        dati = tok_r(messaggio, return_tensors="pt", truncation=True, max_length=8192).to(dispositivo)
        with torch.no_grad():
            logit = rr(**dati).logits[0, -1]
        valori = torch.stack([logit[id_yes], logit[id_no]])
        return float(torch.softmax(valori.float(), dim=0)[0])

    punteggi = [punteggio_rerank(c["text"]) for c in top_k]
    ordine_rerank = list(np.argsort(punteggi)[::-1])
    reranked = [top_k[i] for i in ordine_rerank]

    record["prompt_query"] = f"Instruct: {INSTRUCT}\\nQuery: <query>"
    record["prompt_passaggio"] = "<passaggio senza istruzione>"
    record["prompt_rerank"] = "Instruct: ...\\nQuery: <query>\\nPassage: <passaggio> (logit yes/no)"
    record["pooling"] = "ultimo token (last-token), L2-normalizzato"
    record["token_yes_no"] = [int(id_yes), int(id_no)]
    record["embedding_top1"] = top_k[0]["text"][:80]
    record["embedding_posizione_attesa"] = posizione_attesa
    record["rerank_top1"] = reranked[0]["text"][:80]
    record["rerank_punteggi"] = [round(p, 4) for p in punteggi]
    record["esempio_noto_in_cima_embedding"] = posizione_attesa == 0
    record["esempio_noto_in_cima_rerank"] = (
        reranked[0]["doc_id"],
        reranked[0]["block_id"],
    ) == (q0["doc_id"], q0["block_id"])
    in_cima = record["esempio_noto_in_cima_embedding"] or record["esempio_noto_in_cima_rerank"]
    record["stato"] = "CHIUSA" if in_cima else "APERTA (esempio noto non in cima: prompt da rivedere)"
    record["esito"] = (
        f"100 chunk: ricerca embedding (esempio noto in posizione {posizione_attesa}), "
        f"rerank con logit yes/no (in cima: {record['esempio_noto_in_cima_rerank']}); "
        f"prompt query: {record['prompt_query']}"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def _sezione(r: dict) -> str:
    """Sezione di REPORT.md per una verifica, con i campi numerici principali."""
    saltati = ("esito", "stato", "titolo", "verifica", "secondi", "device")
    dati = {k: v for k, v in r.items() if k not in saltati}
    return "\n".join(
        [
            f"## {r.get('verifica')} — {r.get('titolo', '')}",
            f"- esito: {r.get('esito')}",
            f"- stato: **{r.get('stato')}** | secondi: {r.get('secondi')} | device: {r.get('device')}",
            f"- dati: `{json.dumps(dati, ensure_ascii=False)[:700]}`",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solo", default="v10,v11,v12")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=5.0,
        help="VRAM libera minima per la GPU; sotto soglia si esce con 3",
    )
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)
    from ar.gpu_guard import rifiuta_se_strata

    rifiuta_se_strata("verifiche_embeddings.py")  # Strata occupa tutta la GPU: niente job in parallelo

    for nome in ("chunk100.jsonl", "doc6k.json", "query.jsonl"):
        if not (FIXTURE / nome).is_file():
            print(f"fixture mancante: data/fixtures/{nome} (esegui scripts/prepara_coda.py)", file=sys.stderr)
            return 2

    import torch

    dispositivo = a.device
    if dispositivo == "cuda":
        if not torch.cuda.is_available():
            dispositivo = "cpu"
        else:
            liberi = torch.cuda.mem_get_info()[0] / 2**30
            if liberi < a.min_free_gib:
                print(
                    f"GPU occupata: {liberi:.1f} GiB liberi, servono {a.min_free_gib} GiB "
                    "(rilanciare nella finestra libera, o --device cpu)",
                    file=sys.stderr,
                )
                return 3

    scelte = {x.strip().lower() for x in a.solo.split(",") if x.strip()}
    esiti: list[dict] = []
    funzioni = {
        "v10": lambda: v10(dispositivo, a.dtype),
        "v11": lambda: v11(dispositivo),
        "v12": lambda: v12(dispositivo, a.dtype),
    }
    for nome in ("v10", "v11", "v12"):
        if nome not in scelte:
            continue
        t0 = time.perf_counter()
        try:
            record = funzioni[nome]()
        except Exception as e:
            record = {"verifica": nome.upper(), "stato": "APERTA", "esito": f"{type(e).__name__}: {str(e)[:200]}"}
        record["secondi"] = round(time.perf_counter() - t0, 1)
        record["device"] = dispositivo
        esiti.append(record)
        print(f"{nome.upper()}: {record['stato']} — {record['esito'][:120]}")

    import new_run

    run_dir = new_run.create_run("embeddings", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "embeddings.json").write_text(
        json.dumps(esiti, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Verifiche V10, V11, V12 (baseline di embedding)",
                "",
                f"- comando: `python scripts/verifiche_embeddings.py --solo {a.solo} "
                f"--device {dispositivo} --dtype {a.dtype}`",
                f"- commit `{new_run.git_commit(ROOT)}` | fixture in `data/fixtures/` "
                "(100 chunk, documento ~6K token, query con blocco atteso)",
                "",
            ]
            + [_sezione(r) for r in esiti]
            + ["Le licenze dei modelli sono nel campo `licenze`/`licenza` di ogni record.", ""]
        ),
        encoding="utf-8",
    )

    v_dir = new_run.create_run("verifiche", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    report = v_dir / "REPORT.md"
    testo = report.read_text("utf-8") if report.is_file() else "# Verifiche M0\n"
    for r in esiti:
        chiave = MARCATORE.get(str(r.get("verifica", "")).upper())
        if not chiave:
            continue
        righe = [
            chiave,
            "",
            f"## {r.get('verifica')} ({r.get('titolo', '')})",
            "",
            f"- comando: `python scripts/verifiche_embeddings.py --solo "
            f"{str(r.get('verifica')).lower()} --device {dispositivo}`",
            f"- esito: {r.get('esito')}",
            f"- stato: **{r.get('stato')}** | dettagli: `runs/<data>-embeddings/REPORT.md`",
            "",
        ]
        testo = new_run.sostituisci_sezione(testo, chiave, righe)
    report.write_text(testo, encoding="utf-8")

    print(f"report: {run_dir / 'REPORT.md'}")
    chiuse = [r for r in esiti if str(r.get("stato", "")).startswith("CHIUSA")]
    return 0 if esiti and len(chiuse) == len(esiti) else 1


if __name__ == "__main__":
    raise SystemExit(main())
