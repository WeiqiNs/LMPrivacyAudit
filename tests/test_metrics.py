import math

import numpy as np

from lmaudit.metrics import roc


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
