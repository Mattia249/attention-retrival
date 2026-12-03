"""Pool oracle tests (pure functions, no disk I/O)."""

from __future__ import annotations

import itertools

from cr.eval import oracle as O


def test_union_coverage_and_overlaps():
    # gold [100, 200): two overlapping windows cover 100..180 = 80%
    wins = [(10, 20, 90, 150), (18, 30, 140, 180)]
    assert O.union_coverage(wins, 100, 200) == 0.8
    assert O.union_coverage([], 100, 200) == 0.0
    # a window outside gold contributes zero
    assert O.union_coverage([(0, 5, 0, 50)], 100, 200) == 0.0


def test_gold_distance():
    assert O.gold_distance([], 100, 200) is None
    assert O.gold_distance([(0, 5, 0, 60), (9, 12, 260, 300)], 100, 200) == 40
    assert O.gold_distance([(0, 5, 0, 60), (9, 12, 150, 300)], 100, 200) == 0
    # boundary: window ending right where gold starts -> distance 0 (adjacent, non-overlapping)
    assert O.gold_distance([(0, 5, 0, 100)], 100, 200) == 0


def test_token_cost_counts_overlaps_once():
    assert O.token_cost([(0, 10, 0, 1), (5, 15, 0, 1)]) == 15
    assert O.token_cost([]) == 0


def test_unconstrained_oracle_matches_union():
    wins = [(0, 96, 0, 120), (90, 186, 110, 230)]
    cov, greedy = O.returnable_oracle(wins, 100, 200, budget=2048)
    assert cov == O.union_coverage(wins, 100, 200) == 1.0
    assert greedy is False


def test_exact_oracle_picks_best_subset_under_budget():
    # two 100-token windows cover 60 and 30 gold chars; budget allows only one
    wins = [(0, 100, 0, 160), (200, 300, 170, 200)]
    cov, greedy = O.returnable_oracle(wins, 100, 200, budget=100)
    assert greedy is False
    assert abs(cov - 0.6) < 1e-9
    # with budget 200, both are selected
    cov2, _ = O.returnable_oracle(wins, 100, 200, budget=200)
    assert abs(cov2 - 0.9) < 1e-9


def test_exact_oracle_vs_brute_force_on_random_cases():
    import random

    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 7)
        wins = []
        for _ in range(n):
            a = rng.randint(0, 300)
            b = a + rng.randint(5, 60)
            c0 = a * 2 + rng.randint(-5, 5)
            wins.append((a, b, c0, c0 + (b - a) * 2))
        cs, ce = 200, 500
        budget = rng.randint(10, 150)
        cov, greedy = O.returnable_oracle(wins, cs, ce, budget)
        assert not greedy
        best = 0
        for k in range(len(wins) + 1):
            for sub in itertools.combinations(wins, k):
                if O.token_cost(sub) <= budget:
                    best = max(best, O._covered_chars(sub, cs, ce))
        assert abs(cov - best / (ce - cs)) < 1e-12


def test_greedy_oracle_beyond_exact_limit_is_flagged():
    wins = [(i * 10, i * 10 + 10, i * 5, i * 5 + 5) for i in range(40)]
    cov, greedy = O.returnable_oracle(wins, 0, 200, budget=100, max_exact=8)
    assert greedy is True
    assert 0.0 < cov <= 1.0


def test_miss_classes():
    # production ok
    assert O.miss_class(0.6, 1.0, 1.0, 0) == "ok"
    # union below threshold: near -> b, far -> a, no windows -> a
    assert O.miss_class(0.0, 0.3, 0.3, 100) == "b"
    assert O.miss_class(0.0, 0.0, 0.0, 900) == "a"
    assert O.miss_class(0.0, 0.0, 0.0, None) == "a"
    # union ok, returnable ok, but production fails -> ranking
    assert O.miss_class(0.1, 0.9, 0.9, 0) == "c"
    # union ok, but not returnable within budget -> d
    assert O.miss_class(0.1, 0.9, 0.3, 0) == "d"
    # threshold 0.9
    assert O.miss_class(0.7, 0.95, 0.95, 0, threshold=0.9) == "c"
