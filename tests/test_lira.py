import math

import numpy as np
import torch

from lmaudit.lira import LiraPool, fit_gaussians, lira_roc, lira_scores, summarise_lira, train_lira_pool
from lmaudit.metrics import roc
from lmaudit.train import TINY_MODEL, TrainConfig


def synthetic_pool(shift: float, k: int = 16, n: int = 4000) -> LiraPool:
    # Per-example difficulty dominates the score, so only a per-example fit can see the small membership shift.
    rng = np.random.default_rng(0)
    difficulty = rng.normal(0, 3.0, n)
    inclusion = np.stack([rng.permutation(n) < n // 2 for _ in range(k)])
    scores = difficulty + shift * inclusion + rng.normal(0, 0.2, (k, n))
    return LiraPool(inclusion=inclusion, scores=scores)


def test_gaussian_fit_recovers_the_planted_shift_and_lira_beats_a_global_threshold():
    pool = synthetic_pool(shift=0.5)
    fit = fit_gaussians(pool, target=0)
    assert abs(np.mean(fit.mu_in - fit.mu_out) - 0.5) < 0.02
    assert abs(fit.sigma_in - 0.2) < 0.03 and abs(fit.sigma_out - 0.2) < 0.03

    online, offline = lira_roc(pool, 0, online=True), lira_roc(pool, 0, online=False)
    member = pool.inclusion[0]
    assert online.auc > 0.9 and offline.auc > 0.85
    assert online.tpr_at(0.01) > 0.3
    # The raw score with one threshold is near chance: difficulty swamps the shift.
    assert roc(pool.scores[0][member], pool.scores[0][~member]).auc < 0.6


def test_without_a_shift_lira_is_at_chance():
    assert abs(lira_roc(synthetic_pool(shift=0.0), 0, online=True).auc - 0.5) < 0.05


def test_pool_trains_each_model_on_half_the_examples(tmp_path):
    pool_chunks = torch.randint(0, 1000, (16, 12), generator=torch.Generator().manual_seed(0))
    cfg = TrainConfig(model_name=TINY_MODEL, lora_rank=4, lora_alpha=8, device="cpu", epochs=1, batch_size=4)
    pool = train_lira_pool(3, cfg, pool_chunks, tmp_path)
    assert pool.inclusion.shape == pool.scores.shape == (3, 16)
    assert (pool.inclusion.sum(1) == 8).all()
    assert not (pool.inclusion[0] == pool.inclusion[1]).all()
    assert len({tuple(row) for row in pool.scores.round(6)}) == 3


def test_examples_a_shadow_side_never_saw_are_left_out_not_scored_as_zero():
    # With 3 shadows about a quarter of the examples have no "in" or no "out" model; a fitted mean of 0 for them
    # would flood the top of the ranking with non-members.
    pool = synthetic_pool(shift=0.5, k=4)
    fit = fit_gaussians(pool, target=0)
    shadow_in = pool.inclusion[1:].sum(0)
    assert np.isnan(fit.mu_in[shadow_in == 0]).all() and np.isnan(fit.mu_out[shadow_in == 3]).all()
    online = lira_roc(pool, 0, online=True)
    assert online.scores_in.size + online.scores_out.size == int(((shadow_in > 0) & (shadow_in < 3)).sum())
    # 0.26 here; scoring the unfittable examples as 0 gave 0.01.
    assert online.tpr_at(0.01) > 0.15
    assert lira_roc(pool, 0, online=False).tpr_at(0.01) > 0.1


def test_summary_averages_every_target_and_pairs_the_two_attacks():
    pool = synthetic_pool(shift=0.5, k=4, n=1000)
    documents = np.repeat(np.arange(250), 4)
    summary = summarise_lira(pool, documents, n_boot=100)

    # The same examples for both attacks: the ones each target's shadows cover on both sides.
    expected = []
    for target in range(4):
        shadow_in = np.delete(pool.inclusion, target, axis=0).sum(0)
        covered, member = (shadow_in > 0) & (shadow_in < 3), pool.inclusion[target]
        scores = [lira_scores(pool, target, online=online) for online in (True, False)]
        expected.append([roc(s[covered & member], s[covered & ~member]).auc for s in scores])
    online, offline = np.mean(expected, axis=0)
    assert np.isclose(summary.online.auc.point, online) and np.isclose(summary.offline.auc.point, offline)

    difference = summary.online_minus_offline.auc
    assert np.isclose(difference.point, online - offline)
    assert difference.low < difference.point < difference.high
    # Paired: the two attacks move together across resamples, so their difference varies less than an unpaired one.
    on, off = summary.online.auc, summary.offline.auc
    assert difference.high - difference.low < math.hypot(on.high - on.low, off.high - off.low)
