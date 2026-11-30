"""Loss: KL nel documento (distillazione) e InfoNCE a livello di span.

Fase: M3-S10-T2.
Contratto: docs/fasi/M3-training-indexer.md (S10-T2), docs/02-formati-dati.md
(Etichette del teacher) e data/jobs/piano-addestramento-indexer.md (sezione Loss).

Funzioni pure torch (nessun I/O, nessuno stato), tutte differenziabili rispetto ai
punteggi dello studente:

* ``smooth_scores``: box a ``width`` token per documento, mai attraverso i confini;
* ``span_score``: massimo dei punteggi smussati su uno span (lo "stadio 1");
* ``top_peaks``: picchi con soppressione dei non-massimi (selezione, senza grad);
* ``kl_document``: KL(target teacher || softmax studente) dentro un contesto;
* ``infonce_span``: InfoNCE a livello di span con negativi dello stesso contesto e di
  altri contesti del batch.

Convenzioni

* Uno span e' ``(inizio, fine)`` in TOKEN del contesto, semiaperto: ``[inizio, fine)``.
* Un token escluso (``[[pagina N]]``, righe vuote) ha punteggio smussato ``-inf``: non e'
  mai picco, ne' candidato positivo o negativo.
* Il training usa un solo documento per contesto, quindi ``doc_bounds=None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

NEG_INF = float("-inf")


# --------------------------------------------------------------------- smoothing e span


def _segments(n: int, doc_bounds: Tensor | Sequence[int] | None) -> list[tuple[int, int]]:
    """Segmenti [a, b) dei documenti. ``doc_bounds`` = offset cumulativi [n_docs + 1]."""
    if doc_bounds is None:
        return [(0, n)]
    b = [int(x) for x in (doc_bounds.tolist() if isinstance(doc_bounds, Tensor) else doc_bounds)]
    if b[0] != 0 or b[-1] != n or any(y < x for x, y in zip(b, b[1:], strict=False)):
        raise ValueError(f"doc_bounds non valido per S={n}: {b[:3]}...{b[-3:]}")
    return [(x, y) for x, y in zip(b, b[1:], strict=False) if y > x]


def smooth_scores(
    scores: Tensor,
    doc_bounds: Tensor | Sequence[int] | None = None,
    exclude: Tensor | None = None,
    width: int = 15,
) -> Tensor:
    """Smoothing a box dei punteggi, per documento: [S] -> [S] fp32.

    Il valore di un token e' la media dei punteggi dei token validi nella finestra
    centrata di ``width`` token (``width // 2`` per lato), TAGLIATA ai confini del suo
    documento (nessun contributo da un documento vicino; ai bordi la media e' sui token
    che restano). ``doc_bounds``: offset cumulativi [n_docs + 1] (``None`` = un documento).
    ``exclude`` (bool [S], True = token escluso): i token esclusi non contribuiscono alle
    medie dei vicini e il loro valore smussato e' ``-inf``. Differenziabile.
    """
    if scores.ndim != 1:
        raise ValueError("scores deve essere [S]")
    if width < 1 or width % 2 == 0:
        raise ValueError("width deve essere dispari e >= 1")
    s = scores.float()
    n = s.shape[0]
    valid = torch.ones(n, dtype=torch.bool, device=s.device) if exclude is None else ~exclude
    r = width // 2
    x = torch.where(valid, s, torch.zeros_like(s))
    v = valid.to(s.dtype)
    out = torch.empty_like(s)
    for a, b in _segments(n, doc_bounds):
        xs = x[a:b][None, None]
        vs = v[a:b][None, None]
        tot = F.avg_pool1d(xs, width, stride=1, padding=r, count_include_pad=True)[0, 0] * width
        cnt = F.avg_pool1d(vs, width, stride=1, padding=r, count_include_pad=True)[0, 0] * width
        out[a:b] = tot / cnt.clamp_min(1.0)
    return torch.where(valid, out, torch.full_like(out, NEG_INF))


def span_score(smoothed: Tensor, span: tuple[int, int]) -> Tensor:
    """Punteggio di uno span (stadio 1): massimo dei punteggi smussati in ``[inizio, fine)``.

    ``-inf`` se tutti i token dello span sono esclusi. Lo span viene tagliato a [0, S).
    """
    a, b = max(0, int(span[0])), min(smoothed.shape[0], int(span[1]))
    if b <= a:
        raise ValueError(f"span vuoto o fuori dal contesto: {span} (S={smoothed.shape[0]})")
    return smoothed[a:b].max()


def top_peaks(
    smoothed: Tensor,
    k: int,
    separation: int = 96,
    forbidden: Sequence[tuple[int, int]] = (),
) -> Tensor:
    """Indici dei ``k`` picchi piu' alti, con soppressione dei non-massimi (senza grad).

    Greedy: si prende l'argmax, si sopprimono i token a distanza < ``separation`` da lui
    (cosi due picchi distano >= ``separation`` e le finestre di ``separation`` token
    centrate sui picchi non si sovrappongono), si ripete. ``forbidden``: intervalli
    ``[a, b)`` in cui nessun token puo' essere picco. I token ``-inf`` non sono mai
    scelti: puo' restituire meno di ``k`` indici. Ritorna un LongTensor [<= k].
    """
    work = smoothed.detach().clone().float()
    n = work.shape[0]
    for a, b in forbidden:
        work[max(0, int(a)) : min(n, int(b))] = NEG_INF
    picks: list[int] = []
    for _ in range(k):
        p = int(torch.argmax(work))
        if not bool(torch.isfinite(work[p])):
            break
        picks.append(p)
        work[max(0, p - separation + 1) : min(n, p + separation)] = NEG_INF
    return torch.tensor(picks, dtype=torch.long, device=smoothed.device)


# --------------------------------------------------------------------------- KL


def kl_document(scores: Tensor, labels: Any, exclude: Tensor | None = None) -> Tensor:
    """KL(target del teacher || softmax dello studente) dentro un contesto: scalare >= 0.

    ``scores``: punteggi grezzi dello studente [S] (stadio 1, non smussati). ``labels``:
    qualunque oggetto con ``topk_idx`` (posizioni nel contesto), ``topk_p`` (probabilita'
    calibrate) e ``residual_mass`` (come ``ar.types.TeacherLabel`` e la tabella di
    docs/02 "Etichette del teacher"). Il target e' ``topk_p`` sulle posizioni top-k e la
    massa residua distribuita in modo UNIFORME sugli altri token validi; se la somma non e'
    1 (o se le posizioni top-k cadono su token esclusi, che vengono scartati) il target si
    rinormalizza. ``exclude`` (bool [S]): token esclusi, fuori dal softmax.
    Non vincola il livello assoluto dei punteggi (il softmax e' invariante alle traslazioni).
    """
    s = scores.float()
    n = s.shape[0]
    dev = s.device
    valid = torch.ones(n, dtype=torch.bool, device=dev) if exclude is None else ~exclude
    idx = torch.as_tensor(labels.topk_idx, dtype=torch.long, device=dev)
    p = torch.as_tensor(labels.topk_p, dtype=torch.float32, device=dev)
    keep = valid[idx]
    idx, p = idx[keep], p[keep]
    in_top = torch.zeros(n, dtype=torch.bool, device=dev)
    in_top[idx] = True
    others = valid & ~in_top
    target = torch.zeros(n, dtype=torch.float32, device=dev)
    target[idx] = p
    n_oth = int(others.sum())
    resid = float(labels.residual_mass)
    if n_oth > 0 and resid > 0:
        target[others] = resid / n_oth
    total = target.sum()
    if not bool(total > 0):
        raise ValueError("target del teacher vuoto")
    target = target / total
    logp = torch.log_softmax(s.masked_fill(~valid, NEG_INF), dim=0)
    pos = target > 0
    return (target[pos] * (target[pos].log() - logp[pos])).sum()


# --------------------------------------------------------------------------- InfoNCE


def infonce_span(
    smoothed: Sequence[Sequence[Tensor | None]],
    home: Sequence[int],
    answer_spans: Sequence[Sequence[tuple[int, int]]],
    *,
    tau: float,
    n_hard_same: int = 4,
    n_cross_topk: int = 1,
    margin: int = 96,
    window: int = 96,
) -> tuple[Tensor, dict[str, float]]:
    """InfoNCE a livello di span (M3-S10-T2). FIRMA DI RIFERIMENTO per dataloader e ciclo.

    Un batch ha ``C`` contesti (uno per documento, di lunghezza ``S_c`` token) e ``Q``
    domande; la domanda ``i`` appartiene al contesto ``home[i]``.

    Argomenti
        smoothed: ``smoothed[i][c]`` = punteggi SMUSSATI (``smooth_scores`` con ``exclude``,
            quindi ``-inf`` sui token esclusi) della domanda ``i`` sui token del contesto
            ``c``, tensore [S_c] con grad. Serve per ogni coppia (i, c) con ``c != home[i]``
            che si vuole usare come negativo cross-contesto; ``None`` = coppia non calcolata
            (nessun negativo da li'). ``smoothed[i][home[i]]`` e' obbligatorio.
        home: ``home[i]`` = indice del contesto della domanda ``i`` (lunghezza ``Q``).
        answer_spans: ``answer_spans[i]`` = lista di span ``(inizio, fine)`` di risposta, in
            token del contesto ``home[i]``, semiaperti ([inizio, fine)); positivo = il massimo
            sugli span (un solo span nel caso comune). Almeno uno span.
        tau: temperatura fissa (logit = punteggio smussato / tau).
        n_hard_same: negativi (a), quanti per domanda: picchi del contesto ``home[i]``
            (soppressione dei non-massimi a distanza ``window``), fuori da
            ``[inizio - margin, fine + margin)`` di OGNI span di risposta.
        n_cross_topk: negativi (b), quanti per ogni altro contesto: i top-k picchi smussati
            (stessa soppressione) della stessa domanda su quel contesto.
        margin, window: in token (default 96 = finestre dello stadio 1).

    Punteggio di un negativo = valore smussato nel picco (centro della finestra di
    ``window`` token): il gradiente fluisce li'. I token ``-inf`` non sono mai candidati.

    Ritorna ``(loss, diag)``. ``loss`` = media sulle domande valide della cross-entropy
    con il positivo in posizione 0 (scalare con grad; 0 con grad se nessuna e' valida).
    Una domanda e' scartata (``n_skipped``) se il positivo e' ``-inf`` (span tutto escluso)
    o se non ha alcun negativo. ``diag`` (float): ``acc_top1`` (frazione di domande in
    cui il positivo supera tutti i negativi), ``pos_mean`` e ``neg_mean`` (punteggi, non
    logit, mediati su domande e negativi), ``margin_mean`` (positivo - miglior negativo),
    ``n_queries`` (usate), ``n_skipped``, ``n_neg_mean``.
    """
    losses: list[Tensor] = []
    acc: list[float] = []
    pos_m: list[float] = []
    neg_m: list[float] = []
    gap: list[float] = []
    n_neg: list[int] = []
    skipped = 0
    for i, c0 in enumerate(home):
        sm_home = smoothed[i][c0]
        if sm_home is None:
            raise ValueError(f"smoothed[{i}][{c0}] (contesto della domanda) e' obbligatorio")
        spans = list(answer_spans[i])
        if not spans:
            raise ValueError(f"domanda {i}: nessuno span di risposta")
        pos = torch.stack([span_score(sm_home, sp) for sp in spans]).max()
        negs: list[Tensor] = []
        if n_hard_same > 0:
            forb = [(a - margin, b + margin) for a, b in spans]
            pk = top_peaks(sm_home, n_hard_same, window, forb)
            if pk.numel():
                negs.append(sm_home[pk])
        if n_cross_topk > 0:
            for c, sm in enumerate(smoothed[i]):
                if c == c0 or sm is None:
                    continue
                pk = top_peaks(sm, n_cross_topk, window)
                if pk.numel():
                    negs.append(sm[pk])
        if not bool(torch.isfinite(pos)) or not negs:
            skipped += 1
            continue
        neg = torch.cat(negs)
        logits = torch.cat([pos.reshape(1), neg]) / tau
        losses.append(
            F.cross_entropy(logits[None], torch.zeros(1, dtype=torch.long, device=logits.device))
        )
        acc.append(float(bool(pos.detach() > neg.detach().max())))
        pos_m.append(float(pos.detach()))
        neg_m.append(float(neg.detach().mean()))
        gap.append(float(pos.detach() - neg.detach().max()))
        n_neg.append(int(neg.numel()))
    n = len(losses)
    if n:
        loss = torch.stack(losses).mean()
    else:
        ref = next((t for row in smoothed for t in row if t is not None), None)
        # nessuna domanda valida: zero con grad (backward innocuo), senza nan da -inf * 0
        loss = ref.nan_to_num(0.0, 0.0, 0.0).sum() * 0.0 if ref is not None else torch.zeros(())

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    diag = {
        "acc_top1": mean(acc),
        "pos_mean": mean(pos_m),
        "neg_mean": mean(neg_m),
        "margin_mean": mean(gap),
        "n_queries": float(n),
        "n_skipped": float(skipped),
        "n_neg_mean": mean([float(x) for x in n_neg]),
    }
    return loss, diag
