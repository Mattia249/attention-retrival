"""Baseline chunk_rag (M0-S3-T3): chunk, testo dai char-offset, budget, ibrido, cache, righe.

Nessun modello vero: embedder e reranker sono finti (niente GPU, niente rete). Si caricano solo
tokenizer dalla cache locale (Qwen3.5 e Qwen3-Reranker), con skip se mancano.
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from ar.eval.baselines import chunk_rag as C
from ar.train import data as D
from ar.train import eval_rapida as E

ROOT = Path(__file__).resolve().parents[1]


def _corpus(testi: list[str], esclusi: list[np.ndarray] | None = None) -> E.CorpusDev:
    """CorpusDev a mano: un token = una parola (``\\S+``), offset in caratteri."""
    offsets = [[(m.start(), m.end()) for m in re.finditer(r"\S+", t)] for t in testi]
    return _corpus_da(testi, offsets, esclusi)


def _corpus_da(testi, offsets, esclusi=None) -> E.CorpusDev:
    limiti = np.cumsum([0] + [len(o) for o in offsets]).astype(np.int64)
    ids = [f"d{i}" for i in range(len(testi))]
    if esclusi is None:
        esclusi = [np.zeros(len(o), bool) for o in offsets]
    return E.CorpusDev(
        hidden_dir=None,
        doc_ids=ids,
        limiti=limiti,
        offsets=[np.asarray(o, np.int32).reshape(-1, 2) for o in offsets],
        esclusi=np.concatenate(esclusi) if esclusi else np.zeros(0, bool),
        testi=dict(zip(ids, testi, strict=True)),
    )


def _parole(n: int, prefisso: str = "pa") -> str:
    return " ".join(f"{prefisso}{i:05d}" for i in range(n))


def _emb_finta(testi: list[str]) -> np.ndarray:
    """Vettori deterministici (non normalizzati: la cache non deve dipenderne)."""
    return np.array([[len(t), sum(map(ord, t)) % 97 + 1, 1.0] for t in testi], np.float32)


def _domanda(corpus, doc_id: str, token: int, lingua: str, qid: str) -> dict:
    """Domanda la cui risposta e' la parola al token ``token`` del documento ``doc_id``."""
    di = corpus.doc_ids.index(doc_id)
    off = corpus.offsets[di]
    ca, cb = int(off[token, 0]), int(off[token, 1])
    parola = corpus.testi[doc_id][ca:cb]
    return {
        "qid": qid,
        "doc_id": doc_id,
        "type": "puntuale",
        "lingua": lingua,
        "question": parola,
        "answer_char_spans": [[ca, cb]],
        "answer_text": parola,
        "header_text": None,
    }


def _indice_chunk_con_token(chunks, globale: int) -> int:
    return next(i for i, (_, a, b) in enumerate(chunks) if a <= globale < b)


def _rerank_finto(domanda, testi, formato_rerank=None):
    return np.zeros(len(testi))


# ---------------------------------------------------------------------------
# (a) chunk: copertura, sovrapposizione, confini di documento
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lunghezze",
    [[1], [511], [512], [513], [960], [1408], [1200], [0, 1000, 0, 2000], [3, 0]],
)
def test_chunk_coprono_i_token_con_sovrapposizione_64(lunghezze):
    corpus = _corpus([_parole(n, f"p{i}") for i, n in enumerate(lunghezze)])
    chunks = C.costruisci_chunk(corpus, 512, 64)
    assert [d for d, _, _ in chunks] == sorted(d for d, _, _ in chunks)
    for di, n in enumerate(lunghezze):
        s = int(corpus.limiti[di])
        mine = [(a, b) for d, a, b in chunks if d == di]
        if n == 0:
            assert mine == []
            continue
        copertura = np.zeros(n, int)
        for a, b in mine:
            assert s <= a < b <= s + n  # mai a cavallo di documenti
            assert b - a <= 512
            copertura[a - s : b - s] += 1
        assert copertura.min() >= 1  # nessun token perso
        assert copertura.max() <= 2  # i token in comune stanno al massimo in due chunk
        assert mine[0][0] == s and mine[-1][1] == s + n  # l'ultimo chunk arriva in fondo
        for (a1, _), (a2, _) in zip(mine, mine[1:], strict=False):
            assert a2 - a1 == 448  # passo token_chunk - sovrapposizione
        for (_, b1), (a2, _) in zip(mine, mine[1:], strict=False):
            assert b1 - a2 == 64  # sovrapposizione esatta tra consecutivi
        if len(mine) > 1:
            assert mine[-1][1] - mine[-1][0] > 64  # la coda non e' mai contenuta nella precedente


def test_chunk_documento_da_512_e_uno_solo():
    corpus = _corpus([_parole(512)])
    assert C.costruisci_chunk(corpus) == [(0, 0, 512)]


def test_chunk_si_saltano_solo_quelli_interamente_esclusi():
    n = 1200
    esc = np.zeros(n, bool)
    esc[:960] = True  # chunk [0,512) e [448,960) esclusi per intero; [896,1200) no
    assert C.costruisci_chunk(_corpus([_parole(n)], [esc])) == [(0, 896, 1200)]
    esc2 = np.zeros(n, bool)
    esc2[:100] = True  # il primo chunk e' esclusa solo in parte: resta
    assert [c[1] for c in C.costruisci_chunk(_corpus([_parole(n)], [esc2]))] == [0, 448, 896]


def test_chunk_parametri_non_validi():
    corpus = _corpus([_parole(10)])
    with pytest.raises(ValueError):
        C.costruisci_chunk(corpus, 512, 512)
    with pytest.raises(ValueError):
        C.costruisci_chunk(corpus, 0, 0)


# ---------------------------------------------------------------------------
# (b) testo dai char-offset
# ---------------------------------------------------------------------------


def test_testo_chunk_ricostruisce_il_testo_dai_char_offset():
    # token: Ciao(0) è(1) già(2) perché(3) città(4) €100(5) naïve(6) áb(7) fine(8)
    testo = "Ciao è già\n\nperché città\n€100 naïve áb fine"
    corpus = _corpus([testo])
    assert C.testo_chunk(corpus, (0, 1, 4)) == "è già\n\nperché"
    assert C.testo_chunk(corpus, (0, 3, 6)) == "perché città\n€100"
    assert C.testo_chunk(corpus, (0, 7, 8)) == "áb"
    assert C.testo_chunk(corpus, (0, 0, 9)) == testo
    with pytest.raises(ValueError):
        C.testo_chunk(corpus, (0, 5, 10))


def test_testo_chunk_coordinate_globali_su_piu_documenti():
    corpus = _corpus(["uno due", "tre quattro cinque"])
    assert C.testo_chunk(corpus, (1, 3, 5)) == "quattro cinque"
    with pytest.raises(ValueError):
        C.testo_chunk(corpus, (0, 1, 3))  # attraversa il confine del documento 0


def _tokenizer_qwen35():
    from transformers import AutoTokenizer

    cfg = yaml.safe_load((ROOT / "configs" / "backbone.yaml").read_text("utf-8"))
    try:
        return AutoTokenizer.from_pretrained(
            cfg["model"], revision=cfg["revision"], local_files_only=True
        )
    except OSError as e:
        pytest.skip(f"tokenizer Qwen3.5 non in cache: {e}")


def test_chunk_su_offset_del_tokenizer_qwen35_sono_allineati():
    fixture = ROOT / "data" / "fixtures" / "doc6k.json"
    if not fixture.is_file():
        pytest.skip("fixture doc6k assente")
    testo = json.loads(fixture.read_text("utf-8"))["testo"]
    tok = _tokenizer_qwen35()
    ids, off = D.tokenizza_documento(tok, testo)
    corpus = _corpus_da([testo], [off], [D.maschera_token_esclusi(testo, off)])
    chunks = C.costruisci_chunk(corpus)
    n = len(ids)
    assert len(chunks) == 1 + -(-(n - 512) // 448)  # n > 512: passo 448 fino alla fine
    for _, a, b in chunks:
        # il testo del chunk, ri-tokenizzato, e' il testo dei suoi token (nessuno sfasamento)
        assert tok.decode(ids[a:b].tolist()) == C.testo_chunk(corpus, (0, a, b))


# ---------------------------------------------------------------------------
# (c) budget: i token sovrapposti non si contano due volte
# ---------------------------------------------------------------------------


def test_budget_non_conta_due_volte_i_token_sovrapposti():
    corpus = _corpus([_parole(1408)])
    chunks = C.costruisci_chunk(corpus)  # [0,512), [448,960), [896,1408)
    assert len(chunks) == 3
    finestre = [(d, a, b, 1.0 - 0.1 * i) for i, (d, a, b) in enumerate(chunks)]
    due = E.applica_budget(finestre[:2], 1024)
    assert sum(b - a for _, a, b in due) == 960  # 512 + 448 nuovi, non 1024
    tre = E.applica_budget(finestre, 1024)
    assert sum(b - a for _, a, b in tre) == 1024  # terzo chunk troncato a 64 nuovi
    assert sum(b - a for _, a, b in E.applica_budget(finestre, 960)) == 960


# ---------------------------------------------------------------------------
# (d) RRF e ibrido: unione senza duplicati
# ---------------------------------------------------------------------------


def test_rrf_unione_senza_duplicati_e_ordine():
    out = C._rrf_chunk([[5, 1, 7], [1, 9]])
    idx = [i for i, _ in out]
    assert idx == [1, 5, 9, 7]  # 1 e' in entrambe; 5 (rango 1) prima di 9 (rango 2 in B)
    assert len(idx) == len(set(idx)) == 4
    assert dict(out)[1] == pytest.approx(1 / 61 + 1 / 62)


def test_ibrido_unisce_denso_e_bm25_senza_duplicati():
    corpus = _corpus([_parole(1500, "pa"), _parole(1500, "pb")])
    chunks = C.costruisci_chunk(corpus)  # doc0: 0..3, doc1: 4..7
    n = len(chunks)
    eye = np.eye(n, dtype=np.float32)
    # densi: la query e' vicina all'ultimo chunk di doc1 (indice 6); "pa00700" sta solo nel chunk 1
    sistema = C.ChunkRAG(
        corpus,
        chunks,
        eye,
        embedda_query_fn=lambda q: eye[6],
        rerank_fn=_rerank_finto,
    )
    assert [c[:3] for c in sistema.classifica("pa00700", "it", k_denso=2, rerank=False)] == [
        chunks[6],
        chunks[0],
    ]
    out = sistema.classifica("pa00700", "it", k_denso=2, ibrido=True, rerank=False)
    assert [c[:3] for c in out] == [chunks[6], chunks[1], chunks[0]]
    assert len({c[:3] for c in out}) == len(out) == 3


# ---------------------------------------------------------------------------
# (e) cache: il secondo giro non ricalcola
# ---------------------------------------------------------------------------


def test_cache_dei_chunk_non_ricalcola_al_secondo_giro(tmp_path):
    corpus = _corpus([_parole(1200)])
    chunks = C.costruisci_chunk(corpus)
    chiamate: list[int] = []

    def codifica(testi):
        chiamate.append(len(testi))
        return _emb_finta(testi)

    prima = C.embedda_chunk_con_cache(corpus, chunks, cache_dir=tmp_path, codifica=codifica)
    seconda = C.embedda_chunk_con_cache(corpus, chunks, cache_dir=tmp_path, codifica=codifica)
    assert chiamate == [len(chunks)]
    assert np.array_equal(prima, seconda)
    assert len(list(tmp_path.glob("chunk-*.npy"))) == 1
    # altra sovrapposizione: altri chunk, altra chiave, ricalcolo
    altri = C.costruisci_chunk(corpus, 512, 32)
    C.embedda_chunk_con_cache(
        corpus, altri, token_chunk=512, sovrapposizione=32, cache_dir=tmp_path, codifica=codifica
    )
    assert len(chiamate) == 2
    # file illeggibile: miss, ricalcolo e riscrittura; poi di nuovo nessun ricalcolo
    for f in tmp_path.glob("chunk-*.npy"):
        f.write_bytes(b"non e' un npy")
    rotta = C.embedda_chunk_con_cache(corpus, chunks, cache_dir=tmp_path, codifica=codifica)
    assert len(chiamate) == 3 and np.array_equal(rotta, prima)
    C.embedda_chunk_con_cache(corpus, chunks, cache_dir=tmp_path, codifica=codifica)
    assert len(chiamate) == 3
    # stessi chunk, altro dtype: altra chiave, ricalcolo
    C.embedda_chunk_con_cache(
        corpus, chunks, cache_dir=tmp_path, codifica=codifica, dtype="float16"
    )
    assert len(chiamate) == 4


def test_chiave_della_cache_dipende_da_modello_passo_e_testi():
    corpus = _corpus([_parole(1200)])
    chunks = C.costruisci_chunk(corpus)
    testi = [C.testo_chunk(corpus, c) for c in chunks]
    base = C.chiave_cache(C.QWEN_EMB, 512, 64, chunks, testi)
    assert base == C.chiave_cache(C.QWEN_EMB, 512, 64, list(chunks), list(testi))
    assert base != C.chiave_cache("altro/modello", 512, 64, chunks, testi)
    assert base != C.chiave_cache(C.QWEN_EMB, 512, 32, chunks, testi)
    assert base != C.chiave_cache(C.QWEN_EMB, 512, 64, chunks, testi[::-1])
    # il dtype entra nella chiave: fp16 (GPU) e fp32 (CPU) non si scambiano la cache
    assert base != C.chiave_cache(C.QWEN_EMB, 512, 64, chunks, testi, dtype="float16")
    assert C.chiave_cache(C.QWEN_EMB, 512, 64, chunks, testi, dtype="float16") != (
        C.chiave_cache(C.QWEN_EMB, 512, 64, chunks, testi, dtype="float32")
    )


# ---------------------------------------------------------------------------
# (f) formato delle righe (come E.valuta_bm25 e diagnosi_indexer)
# ---------------------------------------------------------------------------


def test_righe_nel_formato_di_valuta_bm25():
    corpus = _corpus([_parole(1500, "pa"), _parole(1500, "pb")])
    chunks = C.costruisci_chunk(corpus)
    n = len(chunks)
    eye = np.eye(n, dtype=np.float32)
    domande = [_domanda(corpus, "d0", 700, "it", "q1"), _domanda(corpus, "d1", 1400, "en", "q2")]
    oracolo = {
        q["question"]: eye[_indice_chunk_con_token(chunks, di * 1500 + q_tok)]
        for q, di, q_tok in ((domande[0], 0, 700), (domande[1], 1, 1400))
    }
    # "riscaldamento" (da riscalda) non e' una domanda: ha un vettore qualunque
    sistema = C.ChunkRAG(
        corpus,
        chunks,
        eye,
        embedda_query_fn=lambda q: oracolo.get(q, eye[0]),
        rerank_fn=_rerank_finto,
    )
    righe = C.valuta_chunk_rag(corpus, domande, sistema, rerank=False)
    assert len(righe) == 2
    attese = {
        "qid",
        "sistema",
        "doc_id",
        "type",
        "lingua",
        "recall",
        "copertura",
        "copertura_con_header",
        "n_token_restituiti",
        "rango_oro",
        "n_finestre",
        "lung_doc",
        "pos_relativa",
        "latenza_ms",
        "recall@1K",
        "copertura@12K",
    }
    for r, q in zip(righe, domande, strict=True):
        assert attese <= set(r)
        assert r["sistema"] == "chunk_rag_senza_rerank"
        assert r["qid"] == q["qid"] and r["doc_id"] == q["doc_id"] and r["lingua"] == q["lingua"]
        assert r["recall"] == 1.0 and r["copertura"] == 1.0 and r["rango_oro"] == 1
        assert r["recall@1K"] == 1.0 and r["n_token_restituiti"] <= 2048
        assert r["lung_doc"] == 1500
        assert 0.0 <= r["pos_relativa"] < 1.0 and r["latenza_ms"] >= 0.0
    assert righe[0]["pos_relativa"] == pytest.approx(
        domande[0]["answer_char_spans"][0][0] / len(corpus.testi["d0"])
    )


# ---------------------------------------------------------------------------
# (g) rerank: primi 50 riordinati, il resto in ordine di pool
# ---------------------------------------------------------------------------


def test_rerank_riordina_i_primi_50_e_lascia_il_resto_in_ordine():
    corpus = _corpus([_parole(1000)])
    chunks = C.costruisci_chunk(corpus, 10, 2)  # passo 8: ~125 chunk piccoli
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(chunks), 16)).astype(np.float32)
    query = emb[3] + 0.01 * rng.normal(size=16).astype(np.float32)
    viste: list[list[str]] = []

    def rerank_crescente(domanda, testi, formato_rerank=None):
        viste.append(list(testi))
        return np.arange(len(testi), dtype=np.float64)  # l'ultimo del lotto e' il migliore

    sistema = C.ChunkRAG(
        corpus, chunks, emb, embedda_query_fn=lambda q: query, rerank_fn=rerank_crescente
    )
    pool = sistema.classifica("q", "it", k_denso=60, rerank=False)
    assert len(pool) == 60
    out = sistema.classifica("q", "it", k_denso=60, rerank=True)
    assert len(viste) == 1 and len(viste[0]) == 50
    assert viste[0][0] == C.testo_chunk(corpus, pool[0][:3])
    assert [c[:3] for c in out[:50]] == [c[:3] for c in pool[:50][::-1]]
    assert all(c[3] > -1 for c in out[:50])  # punteggi del reranker
    assert [c[:3] for c in out[50:]] == [c[:3] for c in pool[50:]]
    assert all(c[3] == -np.inf for c in out[50:])


# ---------------------------------------------------------------------------
# (h) prompt e pooling: copia di v12 (verificata sul sorgente)
# ---------------------------------------------------------------------------


def _sorgente_v12() -> str:
    return (ROOT / "scripts" / "verifiche_embeddings.py").read_text("utf-8")


def test_istruzione_e_formato_v12_uguali_al_sorgente_di_v12():
    """Formato "v12" (solo confronto) e istruzione: copie di v12, verificate sul sorgente."""
    src = _sorgente_v12()
    istr = re.search(r'^INSTRUCT = "(.+)"$', src, re.MULTILINE)
    assert istr and istr.group(1) == C.INSTRUCT
    assert 'f"Instruct: {INSTRUCT}\\nQuery: {t}"' in src
    assert "f\"Instruct: {INSTRUCT}\\nQuery: {q0['query']}\\nPassage: {testo}\"" in src
    assert "<|im_start|>user\\n{corpo}<|im_end|>\\n<|im_start|>assistant\\n" in src
    assert C._messaggio_rerank("ciao", "passo", "v12") == (
        "<|im_start|>user\n"
        f"Instruct: {C.INSTRUCT}\nQuery: ciao\nPassage: passo"
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    assert C.QWEN_EMB == "Qwen/Qwen3-Embedding-0.6B"
    assert C.QWEN_RERANK == "Qwen/Qwen3-Reranker-0.6B"


def test_prompt_di_query():
    assert C._testo_query("ciao") == f"Instruct: {C.INSTRUCT}\nQuery: ciao"


def test_formato_ufficiale_coincide_con_il_readme_costruito_a_mano():
    atteso = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query and the Instruct "
        'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
        "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
        "<Query>: ciao\n"
        "<Document>: passo"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert C._messaggio_rerank("ciao", "passo") == atteso
    assert C._messaggio_rerank("ciao", "passo", "ufficiale") == atteso
    assert C.FORMATO_RERANK_DEFAULT == "ufficiale"
    assert C.FORMATI_RERANK == ("ufficiale", "v12")


def _readme_reranker() -> str | None:
    """README della snapshot locale di Qwen3-Reranker (solo lettura), o None se manca."""
    cartella = Path.home() / ".cache" / "huggingface" / "hub"
    trovati = sorted(
        (cartella / "models--Qwen--Qwen3-Reranker-0.6B" / "snapshots").glob("*/README.md")
    )
    return trovati[0].read_text("utf-8") if trovati else None


def test_prefisso_e_suffisso_ufficiali_sono_quelli_del_readme():
    readme = _readme_reranker()
    if readme is None:
        pytest.skip("README di Qwen3-Reranker non in cache")
    # il README e' sorgente Python: le stringhe sono scritte con gli escape (raw qui)
    prefisso_nel_readme = (
        r"<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
        r"and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
        r"<|im_end|>\n<|im_start|>user\n"
    )
    suffisso_nel_readme = r"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert prefisso_nel_readme in readme
    assert suffisso_nel_readme in readme
    assert prefisso_nel_readme.encode().decode("unicode_escape") == C.PREFIX_UFFICIALE
    assert suffisso_nel_readme.encode().decode("unicode_escape") == C.SUFFIX_UFFICIALE


def test_formato_non_valido_e_errore_esplicito():
    with pytest.raises(ValueError):
        C._messaggio_rerank("a", "b", "inventato")
    corpus = _corpus([_parole(600)])
    chunks = C.costruisci_chunk(corpus)
    eye = np.eye(len(chunks), dtype=np.float32)
    sistema = C.ChunkRAG(
        corpus, chunks, eye, embedda_query_fn=lambda q: eye[0], rerank_fn=_rerank_finto
    )
    with pytest.raises(ValueError):
        sistema.classifica("x", "it", formato_rerank="inventato")
    with pytest.raises(ValueError):
        C.valuta_chunk_rag(corpus, [], sistema, formato_rerank="inventato")


def test_formato_passa_da_classifica_e_valuta_fino_al_reranker():
    corpus = _corpus([_parole(1000)])
    chunks = C.costruisci_chunk(corpus)
    eye = np.eye(len(chunks), dtype=np.float32)
    formati: list[str] = []

    def rerank_registra(domanda, testi, formato_rerank=None):
        formati.append(formato_rerank)
        return np.zeros(len(testi))

    sistema = C.ChunkRAG(
        corpus, chunks, eye, embedda_query_fn=lambda q: eye[0], rerank_fn=rerank_registra
    )
    sistema.classifica("x", "it")
    assert formati[-1] == "ufficiale"
    sistema.classifica("x", "it", formato_rerank="v12")
    assert formati[-1] == "v12"
    domanda = {
        "qid": "q",
        "doc_id": "d0",
        "type": "puntuale",
        "lingua": "it",
        "question": "x",
        "answer_char_spans": [[0, 2]],
        "answer_text": "x",
        "header_text": None,
    }
    righe = C.valuta_chunk_rag(corpus, [domanda], sistema, formato_rerank="v12")
    assert righe[0]["sistema"] == "chunk_rag_v12" and formati[-1] == "v12"


def test_ultima_parete_con_padding_destro_e_sinistro():
    torch = pytest.importorskip("torch")
    occ = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    destro = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    sinistro = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    assert torch.equal(C._ultima_parete(occ, destro), torch.stack([occ[0, 2], occ[1, 3]]))
    assert torch.equal(C._ultima_parete(occ, sinistro), torch.stack([occ[0, 3], occ[1, 3]]))


def _tokenizer_rerank():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(C.QWEN_RERANK, local_files_only=True)
    except OSError as e:
        pytest.skip(f"tokenizer del reranker non in cache: {e}")


def test_reranker_ids_yes_no():
    tok = _tokenizer_rerank()
    assert tok.convert_tokens_to_ids("yes") == 9693
    assert tok.convert_tokens_to_ids("no") == 2152


def test_formato_ufficiale_tronca_solo_il_documento_e_conserva_prefisso_e_suffisso():
    tok = _tokenizer_rerank()
    pre = tok(C.PREFIX_UFFICIALE, add_special_tokens=False)["input_ids"]
    suf = tok(C.SUFFIX_UFFICIALE, add_special_tokens=False)["input_ids"]
    # documento corto: nessun troncamento; i token sono quelli del messaggio intero
    ids, troncato = C._ids_rerank(tok, "ciao", "passo breve, numeri 42.")
    assert not troncato
    assert ids == tok(C._messaggio_rerank("ciao", "passo breve, numeri 42."))["input_ids"]
    # documento lungo: troncato, entra in MAX_LEN_RERANK, prefisso e suffisso restano interi
    lungo = " ".join(f"tok{i:05d}" for i in range(3000))
    ids, troncato = C._ids_rerank(tok, "domanda", lungo)
    assert troncato and len(ids) <= C.MAX_LEN_RERANK
    assert ids[: len(pre)] == pre
    assert ids[-len(suf) :] == suf  # il logit finale resta quello della risposta
    testo = tok.decode(ids)
    assert "<Instruct>: " + C.INSTRUCT + "\n<Query>: domanda\n<Document>: tok00000" in testo
    assert "tok02999" not in testo  # il documento e' stato tagliato in coda


def test_formato_v12_troncamento_conserva_il_suffisso():
    tok = _tokenizer_rerank()
    msg, troncato = C._tronca_passaggio_v12(tok, "domanda", "pa00001 pa00002")
    assert not troncato and msg == C._messaggio_rerank("domanda", "pa00001 pa00002", "v12")
    lungo = " ".join(f"tok{i:05d}" for i in range(3000))
    msg, troncato = C._tronca_passaggio_v12(tok, "domanda", lungo)
    assert troncato
    ids = tok(msg)["input_ids"]
    assert len(ids) <= C.MAX_LEN_RERANK
    suffisso = tok("<|im_end|>\n<|im_start|>assistant\n")["input_ids"]
    assert ids[-len(suffisso) :] == suffisso  # il logit finale resta quello della risposta
    assert "Query: domanda\nPassage: tok00000" in msg


# ---------------------------------------------------------------------------
# (j) batch per lunghezza: il risultato torna nell'ordine originale
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 4, 7, 100])
def test_per_lunghezza_riporta_nell_ordine_originale(batch):
    rng = np.random.default_rng(1)
    testi = ["".join(rng.choice(list("abcd"), size=int(n))) for n in rng.integers(1, 60, 23)]

    def fn(lotto):
        return np.array([[len(t), sum(map(ord, t)) % 1009] for t in lotto], np.float32)

    atteso = np.array([[len(t), sum(map(ord, t)) % 1009] for t in testi], np.float32)
    assert np.array_equal(C._per_lunghezza(testi, fn, batch), atteso)


def test_per_lunghezza_vuoto():
    assert C._per_lunghezza([], lambda lotto: np.zeros((len(lotto), 2)), 4).shape == (0,)


# ---------------------------------------------------------------------------
# (k) validazione, default su CPU, contatori
# ---------------------------------------------------------------------------


def test_chunk_rag_valida_le_dimensioni_e_normalizza():
    corpus = _corpus([_parole(600)])
    chunks = C.costruisci_chunk(corpus)
    with pytest.raises(ValueError):
        C.ChunkRAG(corpus, chunks, np.ones((3, 4)), embedda_query_fn=None, rerank_fn=_rerank_finto)
    sistema = C.ChunkRAG(
        corpus,
        chunks,
        np.array([[3.0, 4.0], [0.0, 2.0]]),
        embedda_query_fn=lambda q: np.array([0.0, 1.0]),
        rerank_fn=_rerank_finto,
    )
    assert np.allclose(np.linalg.norm(sistema.emb_chunk, axis=1), 1.0)
    assert [c[:3] for c in sistema.classifica("x", "it", k_denso=2, rerank=False)] == [
        chunks[1],
        chunks[0],
    ]
    # query di dimensione diversa dai chunk: errore esplicito, non un prodotto sbagliato
    dimensione_diversa = C.ChunkRAG(
        corpus,
        chunks,
        np.eye(2, 3),
        embedda_query_fn=lambda q: np.array([1.0, 0.0]),
        rerank_fn=_rerank_finto,
    )
    with pytest.raises(ValueError):
        dimensione_diversa.classifica("x", "it", rerank=False)


def test_default_su_cpu_e_contatori_presenti():
    for fn in (C.embedda_query, C.embedda_chunk, C.rerank, C.embedda_chunk_con_cache):
        assert inspect.signature(fn).parameters["device"].default == "cpu", fn.__name__
    assert inspect.signature(C.ChunkRAG).parameters["device"].default == "cpu"
    assert inspect.signature(C.rerank).parameters["formato_rerank"].default == "ufficiale"
    assert inspect.signature(C.ChunkRAG.classifica).parameters["formato_rerank"].default == (
        "ufficiale"
    )
    assert inspect.signature(C.valuta_chunk_rag).parameters["formato_rerank"].default == (
        "ufficiale"
    )
    assert inspect.signature(C.embedda_chunk_con_cache).parameters["dtype"].default is None
    assert C._dtype_di("cpu") == "float32" and C._dtype_di("cuda:0") == "float16"
    assert set(C.TRONCATI) == {"chunk_embedder", "passaggi_rerank"}
    assert C.BUDGETS == [1024, 2048, 4096, 8192, 12288] and C.BUDGET == 2048
