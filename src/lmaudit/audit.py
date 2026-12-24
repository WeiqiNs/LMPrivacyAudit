"""The one-run privacy audit of Steinke, Nasr and Jagielski (2023).

m canaries are each included by an independent fair coin. After training, the auditor guesses "included" for the
`k_pos` highest-scoring canaries and "excluded" for the `k_neg` lowest, abstaining on the rest. Under (eps, delta)-DP
the number of correct guesses is stochastically dominated by Binomial(r, e^eps / (1 + e^eps)) plus a delta term
(their Theorem 5.2), so a count that this distribution makes unlikely at the chosen confidence is evidence that the
training run is not eps-DP. `k_pos` and `k_neg` must be fixed before training: choosing them after seeing the
scores would be a multiple-testing bias the theorem does not cover.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom  # pyright: ignore[reportMissingTypeStubs]  scipy ships no stubs


def p_value(*, m: int, r: int, v: int, epsilon: float, delta: float) -> float:
    """Upper bound on P[at least v of r guesses correct] for an (epsilon, delta)-DP run with m canaries.

    The paper's Algorithm 2 (Appendix D): the binomial tail plus delta times the largest averaged lower tail.
    """
    q = 1 / (1 + math.exp(-epsilon))
    tail = float(binom.sf(v - 1, r, q))
    alpha, lower = 0.0, 0.0
    for i in range(1, v + 1):
        lower += float(binom.pmf(v - i, r, q))
        alpha = max(alpha, lower / i)
    return min(tail + alpha * delta * 2 * m, 1.0)


def epsilon_lower_bound(*, m: int, r: int, v: int, delta: float, confidence: float) -> float:
    """Largest epsilon rejected at `confidence`: every (epsilon, delta)-DP run makes `v` correct this unlikely."""
    target = 1 - confidence
    low, high = 0.0, 1.0
    if p_value(m=m, r=r, v=v, epsilon=low, delta=delta) >= target:
        return 0.0
    while p_value(m=m, r=r, v=v, epsilon=high, delta=delta) < target:
        low, high = high, high * 2
    for _ in range(50):
        mid = (low + high) / 2
        if p_value(m=m, r=r, v=v, epsilon=mid, delta=delta) < target:
            low = mid
        else:
            high = mid
    return low


def one_run_audit(
    scores: np.ndarray, included: np.ndarray, *, k_pos: int, k_neg: int, delta: float, confidence: float
) -> float:
    """Empirical epsilon lower bound from canary scores (higher = more likely included)."""
    m = scores.size
    if included.dtype != np.bool_ or included.shape != scores.shape:
        raise ValueError("`included` must be a boolean array shaped like `scores`")
    if not 0 < confidence < 1 or not 0 <= delta <= 1:
        raise ValueError(f"need 0 < confidence < 1 and 0 <= delta <= 1, got {confidence} and {delta}")
    if k_pos + k_neg > m:
        raise ValueError(f"k_pos + k_neg = {k_pos + k_neg} guesses exceed the {m} canaries")
    order = np.argsort(scores, kind="stable")
    correct = int(included[order[m - k_pos :]].sum()) + int((~included[order[:k_neg]]).sum())
    return epsilon_lower_bound(m=m, r=k_pos + k_neg, v=correct, delta=delta, confidence=confidence)


@dataclass(frozen=True, slots=True)
class AuditConfig:
    """Everything the audit's guarantee needs fixed before training: canary count, seed, guesses, confidence."""

    m: int = 1000
    seed: int = 0
    k_pos: int = 100
    k_neg: int = 100
    confidence: float = 0.95
    # A gradient canary's raw norm, as a multiple of the clip norm. Above 1, so that clipping is what bounds it.
    gradient_magnitude: float = 10.0

    def bound(self, scores: np.ndarray, included: np.ndarray, *, delta: float) -> float:
        return one_run_audit(
            scores, included, k_pos=self.k_pos, k_neg=self.k_neg, delta=delta, confidence=self.confidence
        )
