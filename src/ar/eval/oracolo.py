"""Oracolo del pool di candidati (solo CPU, funzioni pure).

Per una domanda con un solo documento oro e il PRIMO span oro ``[cs, ce)`` (caratteri del documento),
dato un pool di finestre ``(a, b, c0, c1)`` dello stesso documento (token ``[a, b)`` e caratteri
``[c0, c1)`` coperti), calcola quanto dell'oro si puo' coprire:

* ``copertura_unione``: tutte le finestre insieme, senza budget (l'oro e' nel pool?);
* ``oracolo_restituibile``: la miglior scelta di finestre INTERE con costo in token unici <= budget
  (stessa regola di ``applica_budget``: i token sovrapposti si contano una volta);
* ``distanza_oro``: distanza in caratteri tra l'oro e la finestra piu' vicina.

La classificazione dei miss (``classe_miss``) distingue: oro assente dal pool (a), pool vicino ma
finestre che non coprono la soglia (b: confini), oro restituibile in budget ma non restituito dalla
produzione (c: ordinamento), oro non restituibile entro il budget (d).

Definizioni fissate in ``runs/2026-11-27-oracolo-pool/PREREG.md`` prima di guardare i numeri.
"""

from __future__ import annotations

from itertools import combinations

Finestra = tuple[int, int, int, int]  # a, b (token globali), c0, c1 (caratteri nel documento)

DISTANZA_CONFINI = 400  # caratteri: sotto questa distanza la finestra e' "vicina all'oro" (b)


def _unione(intervalli: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for x, y in sorted(i for i in intervalli if i[1] > i[0]):
        if out and x <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], y))
        else:
            out.append((x, y))
    return out


def _car_coperti(finestre: list[Finestra] | tuple[Finestra, ...], cs: int, ce: int) -> int:
    """Caratteri di ``[cs, ce)`` coperti dall'unione degli intervalli ``[c0, c1)`` delle finestre."""
    tot = 0
    for x, y in _unione([(f[2], f[3]) for f in finestre]):
        tot += max(0, min(y, ce) - max(x, cs))
    return tot


def copertura_unione(finestre: list[Finestra], cs: int, ce: int) -> float:
    """Frazione dell'oro ``[cs, ce)`` coperta dall'unione di tutte le finestre (senza budget)."""
    lung = ce - cs
    return _car_coperti(finestre, cs, ce) / lung if lung > 0 else 0.0


def distanza_oro(finestre: list[Finestra], cs: int, ce: int) -> int | None:
    """Distanza minima in caratteri tra l'oro e le finestre; 0 se sovrapposte; None se non ce ne sono."""
    if not finestre:
        return None

    def dist(f: Finestra) -> int:
        if f[3] <= cs:
            return cs - f[3]
        if f[2] >= ce:
            return f[2] - ce
        return 0

    return min(dist(f) for f in finestre)


def costo_token(finestre: list[Finestra] | tuple[Finestra, ...]) -> int:
    """Token unici dell'unione delle finestre (sovrapposizioni contate una volta)."""
    return sum(y - x for x, y in _unione([(f[0], f[1]) for f in finestre]))


def oracolo_restituibile(
    finestre: list[Finestra], cs: int, ce: int, budget: int, max_esatto: int = 16
) -> tuple[float, bool]:
    """Massima copertura dell'oro con finestre intere del pool a costo (token unici) <= ``budget``.

    Restituisce ``(copertura, avido)``. Si considerano solo le finestre che toccano l'oro (le altre
    non aggiungono copertura). Se l'unione di tutte costa <= budget, il risultato e' la copertura
    dell'unione. Altrimenti: ricerca esaustiva su sottoinsiemi se sono al piu' ``max_esatto``; oltre,
    metodo avido (guadagno marginale per token) e flag ``avido=True``.
    """
    lung = ce - cs
    if lung <= 0:
        return 0.0, False
    toccanti = sorted({f for f in finestre if min(ce, f[3]) > max(cs, f[2])})
    if not toccanti:
        return 0.0, False
    if costo_token(toccanti) <= budget:
        return _car_coperti(toccanti, cs, ce) / lung, False
    if len(toccanti) <= max_esatto:
        migliore = (0, 0)  # (car coperti, -costo)
        for k in range(1, len(toccanti) + 1):
            for sott in combinations(toccanti, k):
                c = costo_token(sott)
                if c > budget:
                    continue
                cand = (_car_coperti(sott, cs, ce), -c)
                if cand > migliore:
                    migliore = cand
        return migliore[0] / lung, False
    scelte: list[Finestra] = []
    coperti = 0
    restanti = list(toccanti)
    while restanti:
        corrente = costo_token(scelte)
        miglior = None
        for f in restanti:
            nuovo = scelte + [f]
            costo = costo_token(nuovo)
            if costo > budget:
                continue
            guad = _car_coperti(nuovo, cs, ce) - coperti
            dc = max(1, costo - corrente)
            punteggio = guad / dc
            if guad > 0 and (miglior is None or punteggio > miglior[0]):
                miglior = (punteggio, f)
        if miglior is None:
            break
        scelte.append(miglior[1])
        restanti.remove(miglior[1])
        coperti = _car_coperti(scelte, cs, ce)
    return coperti / lung, True


def classe_miss(
    p: float, u: float, r: float, d: int | None, soglia: float = 0.5, dist: int = DISTANZA_CONFINI
) -> str:
    """'ok' se la produzione copre >= soglia, altrimenti 'a' (assente), 'b' (confini), 'c'
    (ordinamento) o 'd' (budget). ``p``: copertura della produzione al budget; ``u``: copertura
    dell'unione del pool; ``r``: oracolo restituibile al budget; ``d``: distanza dall'oro."""
    if p >= soglia:
        return "ok"
    if u < soglia:
        return "b" if (d is not None and d <= dist) else "a"
    return "c" if r >= soglia else "d"
