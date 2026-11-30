# ruff: noqa: E501
"""Generazione di training con Luna (scripts/genera_luna.py): tutto offline, esecutore finto, corpus finto."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import time
from pathlib import Path

import pytest

from ar.data import riparazione_run as RR
from ar.data import synth

RADICE = Path(__file__).resolve().parents[1]


def _carica():
    path = RADICE / "scripts" / "genera_luna.py"
    spec = importlib.util.spec_from_file_location("genera_luna_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _carica()

RIGHE_FILLER = (
    "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto.",
    "La manutenzione ordinaria deve essere eseguita da personale qualificato secondo le istruzioni del fabbricante.",
    "Le condizioni di fornitura e di pagamento sono indicate nelle pagine successive della presente scheda.",
)
MSG_QUOTA = "You have hit your ChatGPT usage limit (plus plan). Try again in ~87 min."
TRAIN = ["a" * 16, "b" * 16, "c" * 16]
ESCLUSO = "e" * 16
DEV, TEST, CONTRATTO = "d" * 16, "f" * 16, "1" * 16


def _testo(n_pagine: int = 8, k: int = 0) -> str:
    pezzi = []
    for n in range(n_pagine):
        riga = (
            f"Il parametro P{n} dell'impianto Alfa{k}-{n} è fissato a {100 + n} kPa dal costruttore "
            "Beta Industriale S.p.A. nel 2023."
        )
        corpo = "\n".join((*RIGHE_FILLER, riga, *RIGHE_FILLER, *RIGHE_FILLER))
        pezzi.append(f"[[pagina {n}]]\n{corpo}\n")
    return "".join(pezzi)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    estratti = tmp_path / "extracted"
    righe = [
        (TRAIN[0], "train", "principale", "scheda", "it", "g-a"),
        (TRAIN[1], "train", "principale", "scheda", "it", "g-b"),
        (TRAIN[2], "train", "principale", "bilancio", "it", "g-c"),
        (ESCLUSO, "train", "principale", "scheda", "it", "g-e"),
        (CONTRATTO, "train", "controllo_facile", "contratto", "en", "g-1"),
        (DEV, "dev", "principale", "scheda", "it", "g-d"),
        (TEST, "test", "principale", "scheda", "it", "g-f"),
    ]
    (tmp_path / "splits").mkdir()
    with (tmp_path / "splits" / "documents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["doc_id", "split", "ruolo", "tipo", "lingua", "emittente", "gruppo", "pagine", "path"]
        )
        for r in righe:
            w.writerow([r[0], r[1], r[2], r[3], r[4], "Beta Industriale", r[5], 8, "x.pdf"])
    for k, d in enumerate((*TRAIN, ESCLUSO, DEV, TEST)):
        (estratti / d).mkdir(parents=True)
        (estratti / d / "text.txt").write_text(_testo(k=k), encoding="utf-8")
    manifest = [
        {
            "doc_id": d,
            "emittente": "Beta Industriale",
            "titolo": "Scheda tecnica",
            "anno": 2023,
            "tipo": "scheda",
        }
        for d in (*TRAIN, ESCLUSO, DEV, TEST)
    ]
    (tmp_path / "manifest.jsonl").write_text(
        "\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8"
    )
    (tmp_path / "splits" / "esclusi_estrazione.json").write_text(
        json.dumps({"esclusi": {ESCLUSO: "senza testo"}}), encoding="utf-8"
    )
    monkeypatch.setattr(G, "MANIFEST", tmp_path / "manifest.jsonl")
    monkeypatch.setattr(G, "DOCUMENTI", tmp_path / "splits" / "documents.csv")
    monkeypatch.setattr(G, "ESCLUSI", tmp_path / "splits" / "esclusi_estrazione.json")
    monkeypatch.setattr(G, "ESTRATTI", estratti)
    monkeypatch.setattr(G, "DEV_V1", tmp_path / "dev.jsonl")
    monkeypatch.setattr(G, "DEV_DIFFICOLTA", tmp_path / "dev_diff.jsonl")
    return tmp_path


class Finto:
    """Esecutore finto: per ogni finestra risponde con domande costruite dal brano ricevuto."""

    def __init__(self, con_429=False, quota_dal=None, errore=()):
        self.chiamate: list[str] = []
        self.con_429, self.quota_dal, self.errore = con_429, quota_dal, set(errore)

    def risposta(self, prompt: str) -> str:
        brano = prompt.split("--- BRANO / PASSAGE ---")[1]
        linea = next(r for r in brano.splitlines() if "parametro P" in r)
        n = int(linea.split("parametro P")[1].split(" ")[0])
        imp = re.search(r"impianto (\S+) è", linea).group(1)
        q = f"Qual è il valore in kPa di P{n} per l'impianto {imp} secondo Beta Industriale nel 2023?"
        campi = {"chiave": f"{100 + n} kPa", "ambito": "Beta Industriale"}
        domande = [
            {"domanda": q, "citazione": linea, **campi},
            {
                "domanda": "Quale tolleranza dichiara il costruttore Beta Industriale per Alfa nel 2023?",
                "citazione": "Questa frase non compare in nessun punto del brano che hai ricevuto.",
                **campi,
            },
            {
                "domanda": f"Cosa dice il testo sul parametro P{n} per l'impianto {imp} del costruttore?",
                "citazione": linea,
                **campi,
            },
            {"domanda": q, "citazione": linea, **campi},
        ]
        obj = {"domande": domande}
        if self.con_429:
            obj["nota"] = "valore 429"
        return "```json\n" + json.dumps(obj) + "\n```"

    def __call__(self, compiti, outdir, max_parallel):
        res = {}
        for c in compiti:
            self.chiamate.append(c["id"])
            if c["id"] in self.errore:
                res[c["id"]] = {"status": "error", "output": "", "error": "boom", "usage": {}}
                continue
            if self.quota_dal is not None and len(self.chiamate) > self.quota_dal:
                out = MSG_QUOTA
            else:
                out = self.risposta(c["prompt"])
            res[c["id"]] = {
                "status": "ok",
                "output": out,
                "error": None,
                "usage": {
                    "totalTokens": 1000,
                    "input": 800,
                    "output": 200,
                    "cacheRead": 0,
                    "reasoning": 50,
                },
                "duration_s": 0.1,
            }
        return res


def _args(corpus, *extra, cmd="esegui", run="t1"):
    return [
        cmd,
        "--run",
        run,
        "--out-root",
        str(corpus / "synth"),
        "--token-finestra",
        "400",
        "--domande-per-finestra",
        "4",
        *extra,
    ]


def _cartella(corpus, run="t1"):
    return corpus / "synth" / f"train-p3-luna-{run}"


def _domande(corpus, run="t1"):
    return synth._leggi_jsonl(_cartella(corpus, run) / f"train-p3-luna-{run}.jsonl")


def _log(corpus, run="t1"):
    return synth._leggi_jsonl(_cartella(corpus, run) / f"train-p3-luna-{run}.tentativi.jsonl")


# ------------------------------------------------------------------------------------- documenti


def test_documenti_di_training(corpus):
    docs = G.carica_train()
    # train + principale, senza l'escluso dall'estrazione e senza il contratto non estratto
    assert [d.doc_id for d in docs] == sorted(TRAIN)
    assert all(d.split == "train" for d in docs)
    assert docs[0].meta["emittente"] == "Beta Industriale"


def test_disgiunzione_train_dev_test():
    G.verifica_disgiunzione({"a", "b"}, {"c", "d"}, {"g1"}, {"g2"})
    with pytest.raises(ValueError, match="presenti in dev/test"):
        G.verifica_disgiunzione({"a", "b"}, {"b", "d"})
    with pytest.raises(ValueError, match="gruppi"):
        G.verifica_disgiunzione({"a"}, {"c"}, {"g1"}, {"g1"})


def test_avvio_rifiutato_se_un_documento_di_training_e_nel_dev_congelato(corpus):
    (corpus / "dev.jsonl").write_text(json.dumps({"doc_id": TRAIN[0]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="presenti in dev/test"):
        G.carica_train()
    assert G.main(_args(corpus, "--dry-run")) == 1


def test_disgiunzione_sui_dati_veri():
    if not G.DOCUMENTI.is_file() or not G.ESTRATTI.is_dir():
        pytest.skip("dati non presenti")
    righe, valutazione = G.insiemi_documenti()  # alza se train e dev/test si toccano
    assert righe and not ({r["doc_id"] for r in righe} & valutazione)
    assert len(righe) == 348


def test_stratifica_per_lingua_e_tipo_con_seme_fisso():
    docs = [
        synth.DocumentoSintesi(f"{i:016d}", "x", {"tipo": t}, lg)
        for i, (lg, t) in enumerate([("it", "a")] * 30 + [("en", "a")] * 20 + [("it", "b")] * 3)
    ]
    s1 = G.stratifica(docs, 10, 5)
    assert s1 == G.stratifica(docs, 10, 5) and len(s1) == 10
    strati = {(d.lingua, d.meta["tipo"]) for d in s1}
    assert strati == {("it", "a"), ("en", "a"), ("it", "b")}  # lo strato piccolo c'e' comunque
    assert G.stratifica(docs, 10, 6) != s1
    assert len(G.stratifica(docs, 999, 0)) == len(docs)


# --------------------------------------------------------------------------------------- dry run


def test_dry_run_non_chiama_ne_scrive(corpus, capsys):
    f = Finto()
    assert G.main(_args(corpus, "--dry-run"), esecutore=f) == 0
    out = capsys.readouterr().out
    assert not f.chiamate and not (corpus / "synth").exists()
    assert "finestre" in out and "18" in out  # 3 documenti x 6 finestre da una pagina
    assert "token_ingresso_stimati" in out and "rientra_nei_tetti" in out


# ------------------------------------------------------------------------------- giro completo


def test_giro_completo_filtri_log_e_ripresa(corpus):
    f = Finto()
    assert G.main(_args(corpus, "--max-parallel", "4"), esecutore=f) == 0
    cart = _cartella(corpus)
    assert len(f.chiamate) == 18 and len(set(f.chiamate)) == 18
    domande = _domande(corpus)
    assert len(domande) == 18  # una domanda buona per finestra: gli altri tre sono scartati
    testi = {d: (corpus / "extracted" / d / "text.txt").read_text("utf-8") for d in TRAIN}
    for q in domande:
        s, e = q["answer_char_spans"][0]
        assert testi[q["doc_id"]][s:e] == q["answer_text"]  # citazione letterale verificata
        assert q["doc_id"] in TRAIN and q["split"] == "train" and q["hop2"] is None
        assert q["teacher_filter"] is None and q["lingua"] == "it" and q["type"] == "puntuale"
        g = q["generator"]
        assert g["model"] == "openai-codex/gpt-6-luna" and g["prompt_version"] == "p3l2"
        assert g["autocontrollo"]["ambito"] == "Beta Industriale"
        assert g["autocontrollo"]["chiave"].endswith(" kPa")
        assert g["temperature"] is None
        assert q["finestra"][0] <= s < e <= q["finestra"][1] and len(q["pagine"]) == 2
        assert q["qid"].startswith("sy-")
    log = _log(corpus)
    assert len(log) == 18
    r = log[0]
    assert r["proposte"] == 4 and r["accettate"] == 1 and r["token"] == 1000
    assert r["token_in"] == 800 and r["token_out"] == 200
    assert r["motivi"]["citazione_non_trovata"] == 1 and r["motivi"]["duplicata"] == 1
    assert r["motivi"]["dipende_dal_passaggio"] == 1
    assert (
        r["motivi"]["ambito_non_nella_domanda"] == 1
    )  # autocontrollo: la domanda 3 non nomina l'emittente
    riep = json.loads((cart / "riepilogo.json").read_text("utf-8"))
    assert riep["accettate"] == 18 and riep["proposte"] == 72 and riep["finestre_mancanti"] == 0
    assert riep["motivi_di_scarto"]["citazione_non_trovata"] == 18
    assert riep["registro"]["chiamate"] == 18
    # cartella di lavoro propria, con tetti scritti (chiamate_sol = 0: solo Luna)
    tetti = json.loads((cart / "lavoro" / "budget.json").read_text("utf-8"))
    assert tetti["chiamate"] == 400 and tetti["token"] == 3_000_000 and tetti["chiamate_sol"] == 0
    assert (cart / "lavoro" / "registro.jsonl").is_file() and (
        cart / "lavoro" / "cache.jsonl"
    ).is_file()
    # ripresa: nessuna chiamata nuova, stessa uscita (qid compresi)
    prima = (cart / "train-p3-luna-t1.jsonl").read_text("utf-8")
    f2 = Finto()
    assert G.main(_args(corpus), esecutore=f2) == 0
    assert not f2.chiamate and (cart / "train-p3-luna-t1.jsonl").read_text("utf-8") == prima


def test_stessa_logica_di_synth_genera(corpus):
    """Le domande tenute sono quelle di ``synth.genera`` (p3) sulle stesse risposte: cambia solo il backend."""
    f = Finto()
    assert G.main(_args(corpus), esecutore=f) == 0
    mie = {q["qid"]: q for q in _domande(corpus)}

    class Cliente:
        modello = "finto"

        def chat(self, messaggi, *, max_token, temperatura, ragionamento=False):
            prompt = "\n\n".join(m["content"] for m in messaggi)
            return {"testo": f.risposta(prompt), "finish": "stop", "prompt_token": 1,
                    "output_token": 1, "secondi": 0.0}  # fmt: skip

    docs = [d for d in G.carica_train()]
    for d in docs:
        G.completa_tabelle(d)
    synth.genera(
        docs,
        Cliente(),
        corpus / "ref",
        "train-p3-luna-t1",  # stesso nome di run: stesso qid
        obiettivo=10**6,
        domande_per_finestra=4,
        token_finestra=400,
        finestre_per_documento=10**9,
        max_per_documento=10**6,
        prompt_version="p3",
    )
    ref = {q["qid"]: q for q in synth._leggi_jsonl(corpus / "ref" / "train-p3-luna-t1.jsonl")}
    assert set(ref) == set(mie) and len(ref) == 18
    for qid, r in ref.items():
        m = mie[qid]
        for k in ("doc_id", "type", "question", "answer_char_spans", "answer_text", "header_text",
                  "hop2", "lingua", "finestra", "pagine", "teacher_filter", "split"):  # fmt: skip
            assert m[k] == r[k], k
        # stesso backend e stesse domande tenute; cambia solo l'etichetta (e i campi di autocontrollo)
        assert (
            m["generator"]["prompt_version"] == "p3l2" and r["generator"]["prompt_version"] == "p3"
        )
        assert m["generator"]["context_lines"] == r["generator"]["context_lines"]


def test_prompt_unico_e_p3(corpus):
    f = Finto()
    G.main(_args(corpus, "--max-finestre", "1"), esecutore=f)
    cache = RR.Cache(_cartella(corpus) / "lavoro" / "cache.jsonl")
    assert len(cache) == 1
    d = G.carica_train()[0]
    voce = next(v for v in G.pianifica([d], token_finestra=400, per_documento=10**9, seme=0,
                                       domande_per_finestra=4, max_finestre=None) if not v.indice)  # fmt: skip
    # sistema p3 (regola 7 sull'indice, nomi esatti) e dati, in un solo testo
    assert (
        "Do not ask about the index" in voce.prompt or "Non fare domande su indice" in voce.prompt
    )
    assert "Beta Industriale" in voce.prompt and "BRANO / PASSAGE" in voce.prompt
    assert re.fullmatch(r"[A-Za-z0-9_-]+", voce.tid) and voce.tid.count("_") == 1


# ------------------------------------------------------------------------------ tetti e quota


def test_tetto_chiamate_ferma_e_si_riprende_senza_pagare_due_volte(corpus):
    f = Finto()
    argv = _args(corpus, "--pezzo", "5", "--max-chiamate", "10")
    assert G.main(argv, esecutore=f) == 3  # due pezzi da 5, il terzo non ci sta
    assert len(f.chiamate) == 10
    assert not (_cartella(corpus) / "lavoro" / "PAUSA.json").exists()
    assert len(_domande(corpus)) == 10  # uscite parziali comunque scritte
    f2 = Finto()
    assert G.main(_args(corpus, "--pezzo", "5", "--max-chiamate", "30"), esecutore=f2) == 0
    assert len(f2.chiamate) == 8 and not set(f.chiamate) & set(f2.chiamate)
    assert len(_domande(corpus)) == 18
    tetti = json.loads((_cartella(corpus) / "lavoro" / "budget.json").read_text("utf-8"))
    assert tetti["chiamate"] == 30


def test_messaggio_di_quota_scrive_pausa_e_non_si_riprende(corpus):
    f = Finto(quota_dal=4)
    assert G.main(_args(corpus, "--pezzo", "4"), esecutore=f) == 3
    pausa = _cartella(corpus) / "lavoro" / "PAUSA.json"
    assert pausa.is_file() and "quota" in json.loads(pausa.read_text("utf-8"))["motivo"]
    n = len(f.chiamate)
    assert n <= 8  # fermo al pezzo che ha visto il messaggio
    f2 = Finto()
    assert G.main(_args(corpus, "--pezzo", "4"), esecutore=f2) == 3  # ripresa solo manuale
    assert not f2.chiamate
    pausa.unlink()
    time.sleep(1.1)  # l'interruttore conta solo le righe del registro dopo l'avvio (ts al secondo)
    assert G.main(_args(corpus, "--pezzo", "4"), esecutore=f2) == 0
    assert f2.chiamate and len(_domande(corpus)) == 18


def test_un_numero_429_in_una_citazione_non_e_un_messaggio_di_quota(corpus):
    f = Finto(con_429=True)
    assert G.main(_args(corpus), esecutore=f) == 0
    assert not (_cartella(corpus) / "lavoro" / "PAUSA.json").exists()
    assert len(RR.Cache(_cartella(corpus) / "lavoro" / "cache.jsonl")) == 18
    assert RR.e_quota("HTTP 429 Too Many Requests")  # e il filtro e' tornato quello originale


def test_finestre_fallite_si_rifanno_e_il_codice_lo_dice(corpus):
    base = Finto()
    G.main(_args(corpus, "--max-finestre", "3"), esecutore=base)  # per conoscere gli id
    guasto = base.chiamate[1]
    f = Finto(errore=[guasto])
    shutil_run = "t2"
    code = G.main(_args(corpus, "--max-finestre", "3", run=shutil_run), esecutore=f)
    assert code == 4  # chiamate finite, una finestra senza risultato
    riep = json.loads((_cartella(corpus, shutil_run) / "riepilogo.json").read_text("utf-8"))
    assert riep["finestre_mancanti"] == 1 and riep["finestre_con_risultato"] == 2
    f2 = Finto()
    assert G.main(_args(corpus, "--max-finestre", "3", run=shutil_run), esecutore=f2) == 0
    assert f2.chiamate == [guasto]


def test_run_bloccato_sui_parametri(corpus):
    assert G.main(_args(corpus, "--max-finestre", "1"), esecutore=Finto()) == 0
    argv = _args(corpus, "--max-finestre", "1")
    argv[argv.index("--domande-per-finestra") + 1] = "3"
    f = Finto()
    assert G.main(argv, esecutore=f) == 1 and not f.chiamate
    run = json.loads((_cartella(corpus) / "run.json").read_text("utf-8"))
    assert run["prompt_version"] == "p3l2" and run["domande_per_finestra"] == 4


def test_max_parallel_oltre_16_e_rifiutato(corpus):
    assert G.main(_args(corpus, "--max-parallel", "24", "--dry-run")) == 2
    assert G.main(_args(corpus, "--max-parallel", "16", "--dry-run")) == 0


def test_piloto_stratificato_con_tetto_di_finestre(corpus):
    f = Finto()
    assert G.main(_args(corpus, "--piloto", "2", "--max-finestre", "5"), esecutore=f) == 0
    assert len(f.chiamate) == 5
    assert len({c.split("-")[0] for c in f.chiamate}) == 2  # due documenti, finestre ripartite
    assert {q["doc_id"] for q in _domande(corpus)} <= set(TRAIN)


# ------------------------------------------------------------------------- stima, overlap, qualita


def test_stima_estrapola_al_target(corpus, capsys):
    G.main(_args(corpus), esecutore=Finto())
    assert G.main(_args(corpus, "--target", "180", cmd="stima")) == 0
    ris = json.loads((_cartella(corpus) / "stima.json").read_text("utf-8"))
    assert ris["tenute_per_finestra"] == 1.0 and ris["token_per_domanda_tenuta"] == 1000
    assert ris["finestre_necessarie"] == 180 and ris["chiamate_necessarie"] == 180
    assert ris["token_necessari"] == 180_000
    assert ris["finestre_disponibili_nel_training"] == 18 and ris["soffitto_domande"] == 18
    assert ris["target_raggiungibile_con_tutte_le_finestre"] is False


def test_sovrapposizione_lessicale_contro_il_dev(corpus):
    G.main(_args(corpus), esecutore=Finto())
    ref = [
        {"w512": {"sovrapposizione_finestra": 0.6, "sovrapposizione_risposta": 0.4,
                  "copia_banale": False, "copia_risposta": False},
         "w2048": {"sovrapposizione_finestra": 0.8, "sovrapposizione_risposta": 0.4,
                   "copia_banale": True, "copia_risposta": False}}
    ]  # fmt: skip
    (corpus / "dev_diff.jsonl").write_text(json.dumps(ref[0]) + "\n", encoding="utf-8")
    assert G.main(_args(corpus, cmd="sovrapposizione")) == 0
    ris = json.loads((_cartella(corpus) / "sovrapposizione.json").read_text("utf-8"))
    run = ris["run"]
    assert run["n_domande"] == 18 and 0 < run["w512"]["media"] <= 1
    assert run["w2048"]["media"] >= run["w512"]["media"] - 1e-9
    assert ris["dev_p2r1"]["w512"]["sovrapposizione_finestra_media"] == 0.6
    righe = synth._leggi_jsonl(_cartella(corpus) / "sovrapposizione.jsonl")
    assert len(righe) == 18 and all("risposta" in r for r in righe)


class FintoAudit:
    def __init__(self):
        self.chiamate: list[dict] = []

    def __call__(self, compiti, outdir, max_parallel):
        res = {}
        for i, c in enumerate(compiti):
            self.chiamate.append(c)
            grave = i % 5 == 0
            out = json.dumps(
                {
                    "corretta": "si",
                    "autonoma": "no" if grave else "si",
                    "intestazione_ok": "non_applicabile",
                    "gravita": "grave" if grave else "nessuna",
                    "difetti": ["ambito"] if grave else [],
                    "nota": "x 429",
                }
            )
            res[c["id"]] = {"status": "ok", "output": out, "error": None,
                            "usage": {"totalTokens": 500}, "duration_s": 0.1}  # fmt: skip
        return res


def test_campione_qualita_in_cieco_con_terra(corpus):
    G.main(_args(corpus), esecutore=Finto())
    fa = FintoAudit()
    argv = _args(corpus, "--n", "10", "--seme", "3", cmd="campione-qualita")
    assert G.main([*argv, "--dry-run"], esecutore=fa) == 0 and not fa.chiamate
    assert G.main(argv, esecutore=fa) == 0
    assert len(fa.chiamate) == 10
    c = fa.chiamate[0]
    assert c["model"] == "openai-codex/gpt-6.1-terra" and c["thinking"] == "medium"
    # la griglia e' quella del secondo passo e il prompt non rivela l'origine ne' il qid
    assert "Revisioni in cieco" in c["prompt"] and "⟦" in c["prompt"]
    assert "sy-" not in c["prompt"] and "Luna" not in c["prompt"]
    q = _cartella(corpus) / "qualita"
    rap = json.loads((q / "report.json").read_text("utf-8"))
    assert rap["valutati"] == 10 and rap["grave"]["k"] == 2 and rap["grave"]["n"] == 10
    assert rap["autonoma_no"]["k"] == 2 and rap["corretta_non_si"]["k"] == 0
    assert "wilson95" in rap["grave"]
    # lavoro separato dal giro di generazione, con tetti propri
    assert (q / "lavoro" / "budget.json").is_file()
    assert (q / "audit_chiave.json").is_file() and (q / "audit_in.jsonl").is_file()
    regs = RR.Registro(q / "lavoro" / "registro.jsonl").righe()
    assert len(regs) == 10 and {r["livelli"] for r in regs} == {"audit"}
    gen = RR.Registro(_cartella(corpus) / "lavoro" / "registro.jsonl").righe()
    assert len(gen) == 18  # l'audit non tocca il registro della generazione
    # stesso seme, stesso campione
    campione1 = [r["id"] for r in synth._leggi_jsonl(q / "audit_in.jsonl")]
    assert campione1 == [f"a{i:04d}" for i in range(1, 11)]
    chiave = json.loads((q / "audit_chiave.json").read_text("utf-8"))["chiave"]
    c2 = G.campiona(_domande(corpus), 10, 3)
    assert [x["qid"] for x in c2] == [chiave[f"a{i:04d}"]["qid"] for i in range(1, 11)]


def test_il_giro_intero_riusa_le_finestre_pagate_dal_pilota(corpus):
    f1 = Finto()
    assert G.main(_args(corpus, "--piloto", "2", "--max-finestre", "5"), esecutore=f1) == 0
    assert len(f1.chiamate) == 5 and len(_domande(corpus)) == 5
    f2 = Finto()  # stesso run, stesso comando senza i limiti
    assert G.main(_args(corpus), esecutore=f2) == 0
    assert len(f2.chiamate) == 13 and not set(f1.chiamate) & set(f2.chiamate)
    assert len(_domande(corpus)) == 18
    assert json.loads((_cartella(corpus) / "run.json").read_text("utf-8"))["piloto"] == 0


# ------------------------------------------------------------------------------------- p3l2


def test_prompt_p3l2_ha_le_regole_nuove_e_niente_edizioni_dal_brano(corpus):
    d = G.carica_train()[0]
    d.testo = d.testo.replace(
        "Il costruttore garantisce", "Aggiornato a ottobre 2022. Il costruttore garantisce"
    )
    voce = next(
        v
        for v in G.pianifica(
            [d],
            token_finestra=400,
            per_documento=10**9,
            seme=0,
            domande_per_finestra=4,
            max_finestre=None,
        )  # fmt: skip
        if not v.indice and "ottobre 2022" in v.prompt
    )
    assert (
        "edizione / edition" not in voce.prompt
    )  # il brano e' nel prompt, ma non come indizio di ambito
    assert synth.rileva_ambito(
        [d.testo[voce.fin.start : voce.fin.end]]
    )  # (l'indizio di p3 ci sarebbe stato)
    assert (
        '"chiave"' in voce.prompt and "\n13. " in voce.prompt and "\n8. Rispondi" not in voce.prompt
    )
    assert G.PROMPT_VERSION == "p3l2" and G.PROMPT_BASE == "p3"


def _una_finestra(corpus):
    d = G.carica_train()[0]
    G.completa_tabelle(d)
    voce = next(
        v
        for v in G.pianifica(
            [d],
            token_finestra=400,
            per_documento=10**9,
            seme=0,
            domande_per_finestra=4,
            max_finestre=None,
        )  # fmt: skip
        if not v.indice
    )
    linea = next(
        r for r in d.testo[voce.fin.start : voce.fin.end].splitlines() if "parametro P" in r
    )
    return d, voce, linea


def test_elabora_finestra_applica_filtri_letterali_e_autocontrollo(corpus):
    d, voce, linea = _una_finestra(corpus)
    n = int(linea.split("parametro P")[1].split(" ")[0])
    q = f"Qual è il valore in kPa di P{n} per l'impianto secondo Beta Industriale nel 2023?"
    ok = {"chiave": f"{100 + n} kPa", "ambito": "Beta Industriale"}
    proposte = [
        {"domanda": q, "citazione": linea, **ok},
        {"domanda": q.replace("2023?", "2023, edizione maggio 2019?"), "citazione": linea, **ok},
        {
            "domanda": q.replace("valore", "livello"),
            "citazione": linea,
            "chiave": "999 kPa",
            "ambito": "-",
        },
        {"domanda": q.replace("valore", "numero"), "citazione": linea},  # niente autocontrollo
    ]
    grezzo = json.dumps({"domande": proposte})
    acc, riga = G.elabora_finestra(
        d, voce.fin, grezzo, nome_run="x", modello="m", contesto=[], visti=set()
    )
    assert len(acc) == 1 and acc[0]["generator"]["autocontrollo"] == ok
    assert riga["motivi"]["edizione_non_nei_dati"] == 1
    assert riga["motivi"]["chiave_non_nella_citazione"] == 1
    assert riga["motivi"]["autocontrollo_mancante"] == 1
    scarti = [s for s in riga["scarti"] if isinstance(s, dict)]
    assert {s["chiave"] for s in scarti} == {
        f"{100 + n} kPa",
        "999 kPa",
        None,
    }  # il log tiene la chiave di Luna


def test_ricostruisci_rifiuta_un_run_di_un_altra_versione_e_non_lo_tocca(corpus):
    assert G.main(_args(corpus, "--max-finestre", "2"), esecutore=Finto()) == 0
    cart = _cartella(corpus)
    run = json.loads((cart / "run.json").read_text("utf-8"))
    run["prompt_version"] = "p3"  # come pilota1
    (cart / "run.json").write_text(json.dumps(run), encoding="utf-8")
    prima = {p.name: p.read_bytes() for p in cart.glob("*.json*")}
    assert G.main(_args(corpus, cmd="ricostruisci", run="t1")) == 1
    assert {p.name: p.read_bytes() for p in cart.glob("*.json*")} == prima
    f = Finto()
    assert G.main(_args(corpus, "--max-finestre", "2"), esecutore=f) == 1 and not f.chiamate  # lock


def test_rigioca_i_filtri_sulle_tenute_auditate(corpus):
    G.main(_args(corpus, "--max-finestre", "6"), esecutore=Finto())
    domande = _domande(corpus)
    assert len(domande) == 6
    # due difettose (edizione inventata, elenco) tra le tenute, il resto buono
    domande[0] = {
        **domande[0],
        "question": domande[0]["question"].replace("2023?", "edizione maggio 2019?"),
    }
    domande[1] = {
        **domande[1],
        "answer_text": domande[1]["answer_text"] + " Le condizioni sono le seguenti:",
    }
    gravita = ["grave", "lieve", "nessuna", "nessuna", "grave", "nessuna"]
    esiti = {
        q["qid"]: {"gravita": g, "corretta": "si"} for q, g in zip(domande, gravita, strict=True)
    }
    manifest = {
        d: {"emittente": "Beta Industriale", "titolo": "Scheda tecnica", "anno": 2023}
        for d in TRAIN
    }
    rap, righe = G.rigioca(domande, esiti, manifest, G.testo_del_documento)
    assert rap["gravi_tolti"] == {"k": 1, "n": 2} and rap["lievi_tolti"] == {"k": 1, "n": 1}
    assert rap["nessuna_tolte_a_torto"] == {"k": 0, "n": 3}
    assert rap["richiamo_gravi"] == 0.5 and rap["precisione_sui_difettosi"] == 1.0
    assert rap["grave_dopo_il_filtro"] == {"k": 1, "n": 4, "quota": 0.25}
    assert set(rap["per_filtro"]) == {"edizione_non_nei_dati", "introduce_un_elenco"}
    assert len(righe) == 6


def test_rigioco_sui_dati_veri_di_pilota1():
    cart = G.OUT_ROOT / "train-p3-luna-pilota1"
    if not (cart / "qualita" / "risultati.jsonl").is_file() or not G.MANIFEST.is_file():
        pytest.skip("pilota1 non presente")
    domande = G.leggi_jsonl(cart / "train-p3-luna-pilota1.jsonl")
    chiave = json.loads((cart / "qualita" / "audit_chiave.json").read_text("utf-8"))["chiave"]
    esiti = {chiave[r["id"]]["qid"]: r for r in G.leggi_jsonl(cart / "qualita" / "risultati.jsonl")}
    manifest = {r["doc_id"]: r for r in G.leggi_jsonl(G.MANIFEST)}
    rap, _ = G.rigioca(domande, esiti, manifest)
    # stima in-sample dei filtri letterali (nessun LLM): vedi la nota del rapporto
    assert rap["auditate"] == 150 and rap["tenute"] == len(domande) == 966
    assert rap["gravi_tolti"]["n"] == 27 and rap["lievi_tolti"]["n"] == 7
    assert rap["gravi_tolti"]["k"] >= 17 and rap["lievi_tolti"]["k"] >= 3
    assert rap["nessuna_tolte_a_torto"]["k"] <= 10 and rap["nessuna_tolte_a_torto"]["n"] == 116
    assert rap["quota_tolta"] <= 0.2  # il rendimento (tenute/finestra) non crolla


# --------------------------------------------------------------------------- controllo di Terra


class FintoControllo:
    """Terra finto: giudizio dal contenuto del passo (cosi' e' stabile e senza caso)."""

    def __init__(self):
        self.chiamate: list[dict] = []

    def __call__(self, compiti, outdir, max_parallel):
        res = {}
        for c in compiti:
            self.chiamate.append(c)
            p = c["prompt"]
            ok = {"corretta": "si", "autonoma": "si", "intestazione_ok": "non_applicabile",
                  "gravita": "nessuna", "difetti": [], "nota": "x"}  # fmt: skip
            n = int(re.search(r"di P(\d+) per", p).group(1))
            if n % 3 == 0:  # B: il passo non risponde
                esito = {
                    **ok,
                    "corretta": "parziale",
                    "gravita": "grave",
                    "difetti": ["risposta_errata"],
                }
            elif n % 3 == 1:  # C: non autonoma
                esito = {**ok, "autonoma": "no", "gravita": "grave", "difetti": ["non_autonoma"]}
            else:
                esito = ok
            res[c["id"]] = {"status": "ok", "output": json.dumps(esito), "error": None,
                            "usage": {"totalTokens": 1200}, "duration_s": 0.1}  # fmt: skip
        return res


def test_controllo_terra_e_spento_di_default_e_scarta_con_la_regola(corpus):
    f = Finto()
    G.main(_args(corpus), esecutore=f)
    cart = _cartella(corpus)
    assert not (cart / "controllo_terra").exists()  # 'esegui' non chiama Terra
    n = len(_domande(corpus))
    fc = FintoControllo()
    argv = _args(corpus, cmd="controllo-terra")
    assert G.main([*argv, "--dry-run"], esecutore=fc) == 0 and not fc.chiamate
    assert not (cart / "controllo_terra").exists()
    assert G.main(argv, esecutore=fc) == 0
    assert len(fc.chiamate) == n
    c = fc.chiamate[0]
    assert c["model"] == "openai-codex/gpt-6.1-terra" and "Revisioni in cieco" in c["prompt"]
    assert "sy-" not in c["prompt"] and "Luna" not in c["prompt"]
    rap = json.loads((cart / "controllo_terra" / "report.json").read_text("utf-8"))
    assert rap["giudicate"] == n and rap["non_giudicate"] == 0 and rap["regola"] == "AB"
    ab, abc = rap["scartate_per_regola"]["AB"], rap["scartate_per_regola"]["ABC"]
    assert ab["k"] >= 1 and set(ab["per_motivo"]) == {"B_corretta"}
    assert abc["k"] > ab["k"] and "C_non_autonoma" in abc["per_motivo"]
    surv = synth._leggi_jsonl(cart / "train-p3-luna-t1.controllato.jsonl")
    assert len(surv) == rap["sopravvissute"] == n - ab["k"]
    assert all(
        s["teacher_filter"]["regola"] == "AB" and s["teacher_filter"]["corretta"] == "si"
        for s in surv
    )
    assert {s["qid"] for s in surv} <= {q["qid"] for q in _domande(corpus)}
    # costo per domanda tenuta: 1200 token a chiamata contro i 1000 della generazione (Finto)
    costo = rap["costo"]
    assert costo["chiamate"] == n and costo["token"] == 1200 * n
    assert costo["token_per_domanda_giudicata"] == 1200
    assert costo["token_di_generazione_per_domanda_tenuta"] == round(18 * 1000 / n)
    assert costo["extra_relativo_alla_generazione"] == round(1200 / (18 * 1000 / n), 2)
    # registro e tetti separati dalla generazione
    regs = RR.Registro(cart / "controllo_terra" / "lavoro" / "registro.jsonl").righe()
    assert len(regs) == n and {r["livelli"] for r in regs} == {"audit"}
    assert len(RR.Registro(cart / "lavoro" / "registro.jsonl").righe()) == 18
    # ripresa: dalla cache, nessuna chiamata nuova; --regola ABC scarta di piu'
    fc2 = FintoControllo()
    assert G.main([*argv, "--regola", "ABC"], esecutore=fc2) == 0 and not fc2.chiamate
    assert len(synth._leggi_jsonl(cart / "train-p3-luna-t1.controllato.jsonl")) == n - abc["k"]
    # --limite giudica solo un campione (gia' in cache: nessuna chiamata)
    fc3 = FintoControllo()
    assert G.main([*argv, "--limite", "3", "--seme", "9"], esecutore=fc3) == 0 and not fc3.chiamate
    assert len(synth._leggi_jsonl(cart / "train-p3-luna-t1.controllato.jsonl")) <= 3


def test_motivi_scarto_terra_regole():
    tab = {"tipo": "tabella", "corretta": "si", "autonoma": "si", "intestazione_ok": "parziale"}
    assert G.motivi_scarto_terra(tab, "AB") == ["A_intestazione"]
    assert G.motivi_scarto_terra({**tab, "intestazione_ok": None}, "AB") == ["A_intestazione"]
    assert G.motivi_scarto_terra({**tab, "intestazione_ok": "si"}, "AB") == []
    testo = {
        "tipo": "puntuale",
        "corretta": "parziale",
        "autonoma": "no",
        "intestazione_ok": "non_applicabile",
    }
    assert G.motivi_scarto_terra(testo, "AB") == ["B_corretta"]
    assert G.motivi_scarto_terra(testo, "ABC") == ["B_corretta", "C_non_autonoma"]
    assert G.motivi_scarto_terra({**testo, "corretta": "si", "autonoma": "si"}, "ABC") == []


def test_campione_qualita_dalle_sopravvissute_al_controllo(corpus):
    G.main(_args(corpus), esecutore=Finto())
    G.main(_args(corpus, cmd="controllo-terra"), esecutore=FintoControllo())
    argv = _args(
        corpus, "--n", "3", "--seme", "1", "--sorgente", "controllate", cmd="campione-qualita"
    )
    assert G.main(argv, esecutore=FintoAudit()) == 0
    cart = _cartella(corpus)
    assert (cart / "qualita_controllate" / "report.json").is_file()
    assert not (cart / "qualita").exists()  # l'audit del run originale non si tocca


# ---------------------------------------------------------------------------------- split dev


def test_split_train_resta_invariato(corpus):
    """Default e ``--split train`` danno lo stesso percorso, gli stessi parametri e gli stessi documenti di prima."""
    p = G.costruisci_parser()
    implicito = p.parse_args(_args(corpus, "--max-finestre", "1"))
    esplicito = p.parse_args(_args(corpus, "--max-finestre", "1", "--split", "train"))
    assert G.split_di(implicito) == G.split_di(esplicito) == "train"
    assert G.cartella_run(implicito) == corpus / "synth" / "train-p3-luna-t1"
    assert G.cartella_run(esplicito) == G.cartella_run(implicito)
    assert G.nome_run(implicito) == "train-p3-luna-t1"
    assert G.parametri_bloccati(implicito) == {
        "prompt_version": "p3l2",
        "domande_per_finestra": 4,
        "token_finestra": 400,
        "modello": "openai-codex/gpt-6-luna",
        "thinking": "low",
        "split": "train",
    }
    assert G.insiemi_documenti() == G.insiemi_documenti("train")
    righe, altri = G.insiemi_documenti()
    assert [r["doc_id"] for r in righe] == sorted(TRAIN) and altri == {DEV, TEST}
    assert [d.doc_id for d in G.carica_train()] == sorted(TRAIN)
    assert all(d.split == "train" for d in G.carica_train())


def test_insiemi_dev_solo_righe_dev_e_disgiunti_da_train_e_test(corpus):
    righe, altri = G.insiemi_documenti("dev")
    assert [r["doc_id"] for r in righe] == [DEV]
    # train e test, tutte le righe di quei split (anche controllo_facile ed escluso): non il dev
    assert altri == {*TRAIN, ESCLUSO, CONTRATTO, TEST} and DEV not in altri
    docs = G.carica_train("dev")
    assert [d.doc_id for d in docs] == [DEV] and docs[0].split == "dev"


def test_dev_solo_ruolo_principale(corpus):
    csv_path = corpus / "splits" / "documents.csv"
    base = csv_path.read_text(encoding="utf-8")
    csv_path.write_text(
        base + f"{'8' * 16},dev,controllo_facile,contratto,en,Altro,g-8,8,x.pdf\n", encoding="utf-8"
    )
    righe, _ = G.insiemi_documenti("dev")
    assert [r["doc_id"] for r in righe] == [DEV]


def test_dev_non_confronta_il_dev_v1(corpus):
    # DEV_V1 contiene il dev stesso: il controllo non deve scattare
    (corpus / "dev.jsonl").write_text(json.dumps({"doc_id": DEV}) + "\n", encoding="utf-8")
    righe, _ = G.insiemi_documenti("dev")
    assert [r["doc_id"] for r in righe] == [DEV]


def test_dev_rifiuta_sovrapposizione_con_train_o_test(corpus):
    csv_path = corpus / "splits" / "documents.csv"
    base = csv_path.read_text(encoding="utf-8")
    casi = [
        f"{DEV},train,principale,scheda,it,Beta Industriale,g-x,8,x.pdf\n",  # doc_id anche in train
        f"{DEV},test,principale,scheda,it,Beta Industriale,g-x,8,x.pdf\n",  # doc_id anche in test
        f"{'9' * 16},train,principale,scheda,it,Beta Industriale,g-d,8,x.pdf\n",  # gruppo anche in train
    ]
    for riga in casi:
        csv_path.write_text(base + riga, encoding="utf-8")
        with pytest.raises(ValueError, match="presenti in train/test"):
            G.insiemi_documenti("dev")


def test_split_sconosciuto_e_rifiutato():
    with pytest.raises(ValueError, match="non ammesso"):
        G.insiemi_documenti("test")


def test_lock_rifiuta_un_run_con_altro_split(corpus):
    assert G.main(_args(corpus, "--max-finestre", "1"), esecutore=Finto()) == 0
    # controllo diretto: un namespace dev su una cartella di train e' bloccato (nessuna scrittura)
    a_dev = G.costruisci_parser().parse_args(_args(corpus, "--max-finestre", "1", "--split", "dev"))
    with pytest.raises(ValueError, match="bloccato su altri parametri"):
        G.controlla_lock(_cartella(corpus), a_dev)
    # ripresa da CLI: stesso run, run.json che dice dev
    p = _cartella(corpus) / "run.json"
    run = json.loads(p.read_text("utf-8"))
    assert run["split"] == "train"
    run["split"] = "dev"
    p.write_text(json.dumps(run), encoding="utf-8")
    f = Finto()
    assert G.main(_args(corpus, "--max-finestre", "1"), esecutore=f) == 1 and not f.chiamate


def test_run_anteriore_senza_split_si_riprende_come_train(corpus):
    assert G.main(_args(corpus, "--max-finestre", "1"), esecutore=Finto()) == 0
    p = _cartella(corpus) / "run.json"
    run = json.loads(p.read_text("utf-8"))
    del run["split"]  # come blocco1/blocco2: run.json scritto prima di --split
    p.write_text(json.dumps(run), encoding="utf-8")
    f = Finto()
    assert G.main(_args(corpus, "--max-finestre", "1"), esecutore=f) == 0 and not f.chiamate
    assert json.loads(p.read_text("utf-8"))["split"] == "train"


def test_prefisso_dev_e_run_dev_fino_in_fondo(corpus):
    p = G.costruisci_parser()
    assert G.prefisso_run(p.parse_args(_args(corpus, "--split", "dev"))) == "dev-p3-luna-"
    assert G.prefisso_run(p.parse_args(_args(corpus))) == "train-p3-luna-"
    f = Finto()
    assert G.main(_args(corpus, "--split", "dev"), esecutore=f) == 0
    cart = corpus / "synth" / "dev-p3-luna-t1"
    assert cart.is_dir() and not (corpus / "synth" / "train-p3-luna-t1").exists()
    assert len(f.chiamate) == 6  # un solo documento dev: 6 finestre da una pagina
    domande = synth._leggi_jsonl(cart / "dev-p3-luna-t1.jsonl")
    assert len(domande) == 6
    assert {q["doc_id"] for q in domande} == {DEV} and {q["split"] for q in domande} == {"dev"}
    assert all(q["qid"].startswith("sy-") for q in domande)
    assert json.loads((cart / "run.json").read_text("utf-8"))["split"] == "dev"
    # l'audit del campione usa la stessa guardia sugli id del dev
    argv = _args(corpus, "--split", "dev", "--n", "3", cmd="campione-qualita")
    assert G.main(argv, esecutore=FintoAudit()) == 0
    assert (cart / "qualita" / "report.json").is_file()


def test_dry_run_dev_non_scrive_e_dice_lo_split(corpus, capsys):
    f = Finto()
    assert G.main(_args(corpus, "--split", "dev", "--dry-run"), esecutore=f) == 0
    out = capsys.readouterr().out
    assert not f.chiamate and not (corpus / "synth").exists()
    assert "documenti dev: 1 (disgiunti da train/test: verificato)" in out
    assert "documenti di training" not in out


def test_sovrapposizione_e_rigioca_non_supportano_dev(corpus, capsys):
    assert G.main(_args(corpus, "--split", "dev", cmd="sovrapposizione")) == 2
    assert G.main(_args(corpus, "--split", "dev", cmd="rigioca")) == 2
    assert "solo sullo split train" in capsys.readouterr().err


def test_disgiunzione_dev_sui_dati_veri():
    if not G.DOCUMENTI.is_file() or not G.ESTRATTI.is_dir():
        pytest.skip("dati non presenti")
    righe, altri = G.insiemi_documenti("dev")  # alza se dev e train/test si toccano
    assert righe and not ({r["doc_id"] for r in righe} & altri)
