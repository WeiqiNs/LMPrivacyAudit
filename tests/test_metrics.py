import math

import numpy as np
import pytest

from lmaudit.metrics import mean_interval, roc


def test_roc_recovers_the_auc_and_tpr_of_shifted_gaussians():
    rng = np.random.default_rng(0)
    shift = 1.0
    scores_in = rng.normal(shift, 1.0, 20_000)
    scores_out = rng.normal(0.0, 1.0, 20_000)
    curve = roc(scores_in, scores_out)

    # AUC of N(mu, 1) against N(0, 1) is Phi(mu / sqrt(2)); Phi(0.70711) = 0.76025.
    assert abs(curve.auc - 0.76025) < 0.01
    ci = curve.auc_ci()
    assert ci.low < 0.76025 < ci.high
    assert ci.high - ci.low < 0.02
    # At FPR 1% the threshold is z_0.99 = 2.3263, so TPR = 1 - Phi(2.3263 - 1) = 0.09246.
    assert abs(curve.tpr_at(0.01) - 0.09246) < 0.01
    tpr_ci = curve.tpr_at_ci(0.01)
    assert tpr_ci.low < 0.09246 < tpr_ci.high
    assert curve.fpr[0] == curve.tpr[0] == 0.0
    assert curve.fpr[-1] == curve.tpr[-1] == 1.0
    assert np.all(np.diff(curve.fpr) >= 0) and np.all(np.diff(curve.tpr) >= 0)


def test_roc_counts_ties_as_half():
    curve = roc(np.array([1.0, 2.0]), np.array([1.0, 0.0]))
    # Pairs: (1,1) tie -> 0.5, (1,0) win, (2,1) win, (2,0) win -> 3.5 / 4.
    assert math.isclose(curve.auc, 0.875)


def test_document_bootstrap_widens_the_interval_for_clustered_scores():
    # 60 member and 60 non-member documents of 20 identical chunks each: the data hold 120 independent draws,
    # not 2400, so a chunk-level bootstrap understates the spread by about sqrt(20).
    rng = np.random.default_rng(0)
    scores_in = np.repeat(rng.normal(0.5, 1.0, 60), 20)
    scores_out = np.repeat(rng.normal(0.0, 1.0, 60), 20)
    docs_in, docs_out = np.repeat(np.arange(60), 20), np.repeat(np.arange(60, 120), 20)
    chunk = roc(scores_in, scores_out).auc_ci()
    document = roc(scores_in, scores_out, groups_in=docs_in, groups_out=docs_out).auc_ci()
    assert document.point == chunk.point
    assert (document.high - document.low) > 3 * (chunk.high - chunk.low)
    # The width of a 60-vs-60 AUC interval is about 0.2; chunk resampling gives about 0.045.
    assert 0.12 < document.high - document.low < 0.3


def test_a_roc_without_members_or_non_members_is_refused():
    with pytest.raises(ValueError, match="members and non-members"):
        _ = roc(np.array([]), np.array([0.5]))


def test_mean_interval_is_the_student_t_interval():
    # Mean 3, sample sd sqrt(2.5), t_{0.975, 4} = 2.776: half-width 2.776 * sqrt(2.5 / 5) = 1.963.
    interval = mean_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    assert interval.point == 3.0
    assert math.isclose(interval.low, 3 - 1.963, abs_tol=1e-3) and math.isclose(interval.high, 3 + 1.963, abs_tol=1e-3)
    assert math.isnan(mean_interval([1.0]).low)
