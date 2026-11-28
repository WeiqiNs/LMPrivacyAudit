import math

import numpy as np
import pytest
from scipy.stats import chisquare

from lmaudit.audit import one_run_audit
from lmaudit.canaries import gradient_canaries, input_canary_tokens, make_canaries


def test_each_canary_is_included_by_an_independent_fair_coin():
    # 4000 seeds x 6 canaries: each canary's inclusion rate is 1/2 and the 64 joint patterns are uniform.
    draws = np.stack([make_canaries(6, seed).included for seed in range(4000)])
    for column in draws.T:
        assert chisquare([column.sum(), (~column).sum()]).pvalue > 0.001
    patterns = draws @ (1 << np.arange(6))
    assert chisquare(np.bincount(patterns, minlength=64)).pvalue > 0.001
    within = make_canaries(20_000, seed=0).included
    assert chisquare([within.sum(), (~within).sum()]).pvalue > 0.001


def test_canary_material_is_fixed_by_the_seed_and_each_canary_is_distinct():
    canaries = make_canaries(1000, seed=7)
    tokens = input_canary_tokens(canaries, vocab_size=50_000, length=32)
    assert tokens.shape == (1000, 32)
    assert len({tuple(t) for t in tokens.tolist()}) == 1000
    assert (input_canary_tokens(make_canaries(1000, seed=7), vocab_size=50_000, length=32) == tokens).all()
    coords = gradient_canaries(canaries, n_params=5000, magnitude=1.0).coords
    assert coords.unique().numel() == 1000 and int(coords.max()) < 5000
    with pytest.raises(ValueError, match="Dirac canaries"):
        gradient_canaries(canaries, n_params=999, magnitude=1.0)


def test_hand_derived_bounds_from_the_theorem():
    # delta = 0, all r = 100 guesses right: the bound is the eps with q^100 = 0.05, q = e^eps / (1 + e^eps),
    # so eps = logit(0.05^(1/100)) = 3.49297.
    included = np.array([True] * 50 + [False] * 50)
    scores = included.astype(float)
    bound = one_run_audit(scores, included, k_pos=50, k_neg=50, delta=0.0, confidence=0.95)
    assert math.isclose(bound, 3.4929654, abs_tol=1e-5)
    # m = r = v = 1, delta = 0.1: p = q + 2 m delta (1 - q). Setting p = 1 - 0.25 gives 0.8 q = 0.55, q = 0.6875,
    # eps = ln(0.6875 / 0.3125) = ln 2.2.
    bound = one_run_audit(np.array([1.0]), np.array([True]), k_pos=1, k_neg=0, delta=0.1, confidence=0.25)
    assert math.isclose(bound, math.log(2.2), abs_tol=1e-5)


def test_a_perfect_attack_bound_grows_with_m_and_a_random_one_stays_near_zero():
    def bounds(m, perfect):
        canaries = make_canaries(m, seed=m)
        rng = np.random.default_rng(m)
        scores = canaries.included + 0.0 if perfect else rng.random(m)
        return one_run_audit(scores, canaries.included, k_pos=m // 10, k_neg=m // 10, delta=1e-5, confidence=0.95)

    perfect = [bounds(m, perfect=True) for m in (100, 1000, 10_000)]
    assert perfect[0] < perfect[1] < perfect[2]
    assert perfect[2] > 5.0
    assert all(bounds(m, perfect=False) < 0.3 for m in (100, 1000, 10_000))


def test_too_many_guesses_are_rejected():
    with pytest.raises(ValueError, match="exceed"):
        one_run_audit(np.zeros(4), np.zeros(4, dtype=bool), k_pos=3, k_neg=2, delta=0.0, confidence=0.95)
