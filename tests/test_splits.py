"""Group-based splits, roles, and near-duplicates (M0-S2-T3): fully offline without PDFs."""

from __future__ import annotations

import random

from cr.data import dedup, splits


def _doc(i: int, issuer: str, doc_type: str = "bilancio_report_annuale", lang: str = "it") -> dict:
    return {
        "doc_id": f"{i:016x}",
        "emittente": issuer,
        "tipo": doc_type,
        "lingua": lang,
        "lingua_rilevata": lang,
        "pagine": 10,
        "path": f"x/{i}.pdf",
    }


def _corpus(n_issuers: int = 40, per_issuer: int = 3) -> list[dict]:
    docs = []
    for e in range(n_issuers):
        doc_type = ("bilancio_report_annuale", "scheda_tecnica_manuale")[e % 2]
        lang = ("it", "en")[(e // 2) % 2]
        for _ in range(per_issuer):
            docs.append(_doc(len(docs), f"Company {e} S.p.A.", doc_type, lang))
    return docs


def test_normalize_issuer_unifies_variants():
    norm = splits.normalize_issuer
    assert norm("Intesa Sanpaolo S.p.A.") == norm("intesa-sanpaolo") == "intesasanpaolo"
    assert norm("Banco Bilbao Vizcaya Argentaria") == "bbva"
    assert norm(None) == "sconosciuta"


def test_group_never_splits_and_result_is_deterministic(tmp_path):
    docs = _corpus()
    csv1, csv2 = tmp_path / "a.csv", tmp_path / "b.csv"
    splits.write_splits(docs, csv1, seed=3)
    random.Random(0).shuffle(docs)  # input order must not matter
    splits.write_splits(docs, csv2, seed=3)
    assert splits.verify_disjoint(csv1) == []
    a, b = splits.read_splits(csv1), splits.read_splits(csv2)
    assert {k: v["split"] for k, v in a.items()} == {k: v["split"] for k, v in b.items()}
    issuers = {}
    for r in a.values():
        issuers.setdefault(r["gruppo"], set()).add(r["split"])
    assert all(len(s) == 1 for s in issuers.values())


def test_ratios_and_strata_stay_close_to_80_10_10(tmp_path):
    docs = _corpus(60, 3)
    summary = splits.write_splits(docs, tmp_path / "d.csv", seed=1)["principale"]
    total = sum(summary.values())
    assert total == len(docs)
    assert 0.7 <= summary["train"] / total <= 0.9
    assert summary.get("dev", 0) >= 6 and summary.get("test", 0) >= 6
    rows = splits.read_splits(tmp_path / "d.csv").values()
    for doc_type in ("bilancio_report_annuale", "scheda_tecnica_manuale"):
        assert {r["split"] for r in rows if r["tipo"] == doc_type} == {"train", "dev", "test"}


def test_easy_control_and_out_of_scope_never_enter_dev_or_test(tmp_path):
    docs = _corpus(20, 2)
    docs += [_doc(1000 + i, f"Contractor {i} Inc.", "contratto", "en") for i in range(30)]
    docs += [_doc(2000, "Banco Y", "bilancio_report_annuale", "es")]
    res = splits.write_splits(docs, tmp_path / "d.csv")
    assert res["controllo_facile"] == {"train": 30}
    assert res["fuori_ambito"] == {"escluso": 1}
    assert splits.verify_disjoint(tmp_path / "d.csv") == []


def test_near_duplicates_share_group_and_copies_are_excluded(tmp_path):
    base = " ".join(f"clause{i % 37} of contract number {i}" for i in range(400))
    modified = base.replace("number 5 ", "number 5bis ")
    different = " ".join(f"page{i} consolidated balance sheet net profit {i * 7}" for i in range(400))
    sigs = [dedup.signature(t) for t in (base, modified, different)]
    assert sigs[0] is not None
    sim = dedup.similarity(sigs)
    assert sim[0, 1] > 0.8 and sim[0, 2] < 0.2
    assert dedup.signature("too short") is None

    docs = [_doc(i, f"Contractor {i} Inc.", "contratto", "en") for i in range(3)]
    pairs = dedup.similar_pairs(sigs, 0.6)
    groups = splits.build_groups(docs, pairs)
    assert groups[docs[0]["doc_id"]] == groups[docs[1]["doc_id"]] != groups[docs[2]["doc_id"]]
    res = splits.write_splits(
        docs, tmp_path / "d.csv", groups=groups, duplicates=frozenset({docs[1]["doc_id"]})
    )
    assert res["duplicato"] == {"escluso": 1}


def test_large_groups_go_to_train_only_and_eval_splits_span_many_issuers(tmp_path):
    docs = _corpus(40, 2)
    docs += [_doc(5000 + i, "Giant S.p.A.", "bilancio_report_annuale", "it") for i in range(9)]
    splits.write_splits(docs, tmp_path / "d.csv", seed=2)
    rows = splits.read_splits(tmp_path / "d.csv").values()
    assert {r["split"] for r in rows if r["emittente"].startswith("Giant")} == {"train"}
    dev_issuers = {r["gruppo"] for r in rows if r["split"] == "dev"}
    assert len(dev_issuers) >= 3


def test_pinned_issuers_land_in_requested_split_and_rest_rebalances(tmp_path):
    docs = _corpus(40, 2)
    docs += [_doc(7000 + i, "BBVA S.A.", "bilancio_report_annuale", "en") for i in range(4)]
    splits.write_splits(docs, tmp_path / "d.csv", seed=1, pinned_issuers={"bbva": "dev"})
    rows = splits.read_splits(tmp_path / "d.csv").values()
    assert {r["split"] for r in rows if r["emittente"].startswith("BBVA")} == {"dev"}
    assert splits.verify_disjoint(tmp_path / "d.csv") == []


def _write_and_read(docs, path, **kw):
    splits.write_splits(docs, path, seed=3, **kw)
    return splits.read_splits(path)


def _add_with_freeze(old_csv, all_docs, new_csv, pairs=(), duplicates=frozenset()):
    """Re-run split with freezing, matching ``scripts/prepare_dataset.py``."""
    old = splits.read_splits(old_csv)
    groups, fixed, excluded = splits.frozen_groups(all_docs, list(pairs), old, duplicates)
    splits.write_splits(
        all_docs,
        new_csv,
        seed=3,
        groups=groups,
        duplicates=duplicates,
        fixed_groups=fixed,
        excluded=excluded,
    )
    return old, splits.read_splits(new_csv), excluded


def test_adding_documents_does_not_move_existing_ones(tmp_path):
    base = _corpus(40, 2)
    _write_and_read(base, tmp_path / "a.csv")
    added = [_doc(9000 + i, f"NewCo {i} S.p.A.", "ricerca_settore", "it") for i in range(30)]
    # Two new docs from an issuer already in train and one from an issuer already in dev
    rows = splits.read_splits(tmp_path / "a.csv")
    issuer_train = next(r["emittente"] for r in rows.values() if r["split"] == "train")
    issuer_dev = next(r["emittente"] for r in rows.values() if r["split"] == "dev")
    extra = [_doc(9100, issuer_train), _doc(9101, issuer_dev)]
    old, new, excluded = _add_with_freeze(tmp_path / "a.csv", base + added + extra, tmp_path / "b.csv")
    assert splits.verify_frozen(old, new) == []
    assert splits.verify_disjoint(tmp_path / "b.csv") == []
    assert new[f"{9100:016x}"]["split"] == "train"  # follows its group
    assert new[f"{9101:016x}"]["split"] == "dev"  # dev group had 2 docs: room for 1 more
    assert {new[d["doc_id"]]["split"] for d in added} >= {
        "train",
        "dev",
    }  # new groups distribute across splits
    assert excluded == {}


def test_full_eval_group_rejects_additional_documents(tmp_path):
    base = _corpus(40, 3)  # 3 per issuer = cap
    _write_and_read(base, tmp_path / "a.csv")
    rows = splits.read_splits(tmp_path / "a.csv")
    issuer_dev = next(r["emittente"] for r in rows.values() if r["split"] == "dev")
    extra = [_doc(9200, issuer_dev), _doc(9201, issuer_dev)]
    old, new, excluded = _add_with_freeze(tmp_path / "a.csv", base + extra, tmp_path / "b.csv")
    assert excluded == {f"{9200:016x}": "oltre_tetto", f"{9201:016x}": "oltre_tetto"}
    assert (
        new[f"{9200:016x}"]["split"] == "escluso"
        and new[f"{9200:016x}"]["ruolo"] == "oltre_tetto"
    )
    assert splits.verify_frozen(old, new) == []
    assert splits.verify_disjoint(tmp_path / "b.csv") == []


def test_bridge_document_across_splits_is_excluded(tmp_path):
    base = _corpus(40, 2)
    _write_and_read(base, tmp_path / "a.csv")
    rows = splits.read_splits(tmp_path / "a.csv")
    in_train = next(d for d in base if rows[d["doc_id"]]["split"] == "train")
    in_dev = next(d for d in base if rows[d["doc_id"]]["split"] == "dev")
    bridge = _doc(9300, "Bridge S.p.A.")
    all_docs = [*base, bridge]
    idx = {d["doc_id"]: n for n, d in enumerate(all_docs)}
    pairs = [
        (idx[in_train["doc_id"]], idx[bridge["doc_id"]], 0.7),
        (idx[in_dev["doc_id"]], idx[bridge["doc_id"]], 0.7),
    ]
    old, new, excluded = _add_with_freeze(tmp_path / "a.csv", all_docs, tmp_path / "b.csv", pairs)
    assert excluded == {bridge["doc_id"]: "ponte"}
    assert splits.verify_frozen(old, new) == []
    assert splits.verify_disjoint(tmp_path / "b.csv") == []


def test_new_copy_is_excluded_while_assigned_doc_remains():
    old_doc, new_doc = _doc(1, "A S.p.A."), _doc(2, "B S.p.A.")
    docs = [old_doc, new_doc]  # ordered by doc_id: old_doc has smaller index
    old_splits = {old_doc["doc_id"]: {"split": "dev", "ruolo": "principale"}}
    assert splits.copies_to_exclude(docs, [(0, 1, 0.95)], old_splits) == {new_doc["doc_id"]}
    # Even if new_doc has smaller doc_id, it is still excluded
    docs2 = [new_doc, old_doc]
    assert splits.copies_to_exclude(docs2, [(0, 1, 0.95)], old_splits) == {new_doc["doc_id"]}
    # Without history: second one is excluded
    assert splits.copies_to_exclude(docs, [(0, 1, 0.95)]) == {new_doc["doc_id"]}
