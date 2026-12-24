"""ROC curves for membership scores (higher score = more likely a member), with bootstrap confidence intervals."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, t  # pyright: ignore[reportMissingTypeStubs]  scipy ships no stubs


@dataclass(frozen=True, slots=True)
class Interval:
    point: float
    low: float
    high: float


def percentile_interval(point: float, draws: Sequence[float] | np.ndarray, level: float = 0.95) -> Interval:
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(draws, [tail, 100 - tail])
    return Interval(point, float(low), float(high))


def mean_interval(values: Sequence[float], level: float = 0.95) -> Interval:
    """Mean of independent runs with its Student t interval, which needs at least two runs (NaN bounds for one)."""
    x = np.asarray(values, dtype=np.float64)
    mean = float(x.mean())
    if x.size < 2:
        return Interval(mean, math.nan, math.nan)
    half = float(t.ppf((1 + level) / 2, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))
    return Interval(mean, mean - half, mean + half)


@dataclass(frozen=True, slots=True)
class Roc:
    scores_in: np.ndarray
    scores_out: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    # Each score's document. With groups the bootstrap resamples whole documents: chunks of one document are
    # correlated, and membership is assigned per document, so they are not independent draws.
    groups_in: np.ndarray | None = None
    groups_out: np.ndarray | None = None
    n_boot: int = 1000
    level: float = 0.95
    seed: int = 0

    @property
    def auc(self) -> float:
        return _auc(self.scores_in, self.scores_out)

    def tpr_at(self, fpr: float) -> float:
        return _tpr_at(self.scores_in, self.scores_out, fpr)

    def auc_ci(self) -> Interval:
        return self._bootstrap(_auc)

    def tpr_at_ci(self, fpr: float) -> Interval:
        return self._bootstrap(lambda a, b: _tpr_at(a, b, fpr))

    def resampled(self, copies: np.ndarray) -> "Roc":
        """The ROC with document d's scores repeated `copies[d]` times."""
        if self.groups_in is None or self.groups_out is None:
            raise ValueError("resampling documents needs each score's document")
        return roc(
            np.repeat(self.scores_in, copies[self.groups_in]), np.repeat(self.scores_out, copies[self.groups_out])
        )

    def _bootstrap(self, stat: Callable[[np.ndarray, np.ndarray], float]) -> Interval:
        """Percentile bootstrap: resamples documents when groups are given, otherwise members and non-members
        separately, score by score."""
        rng = np.random.default_rng(self.seed)
        if self.groups_in is None or self.groups_out is None:
            draws = [
                stat(rng.choice(self.scores_in, self.scores_in.size), rng.choice(self.scores_out, self.scores_out.size))
                for _ in range(self.n_boot)
            ]
        else:
            docs, inverse = np.unique(np.concatenate([self.groups_in, self.groups_out]), return_inverse=True)
            doc_in, doc_out = inverse[: self.groups_in.size], inverse[self.groups_in.size :]
            draws = []
            while len(draws) < self.n_boot:
                copies = np.bincount(rng.integers(docs.size, size=docs.size), minlength=docs.size)
                scores_in = np.repeat(self.scores_in, copies[doc_in])
                scores_out = np.repeat(self.scores_out, copies[doc_out])
                if scores_in.size and scores_out.size:  # a draw with no member or no non-member has no ROC
                    draws.append(stat(scores_in, scores_out))
        return percentile_interval(stat(self.scores_in, self.scores_out), draws, self.level)


def roc(
    scores_in: np.ndarray,
    scores_out: np.ndarray,
    *,
    groups_in: np.ndarray | None = None,
    groups_out: np.ndarray | None = None,
) -> Roc:
    scores_in = np.asarray(scores_in, dtype=np.float64)
    scores_out = np.asarray(scores_out, dtype=np.float64)
    if not scores_in.size or not scores_out.size:
        raise ValueError(f"a ROC needs members and non-members, got {scores_in.size} and {scores_out.size}")
    thresholds = np.unique(np.concatenate([scores_in, scores_out]))
    # Counts of scores >= each ascending threshold, reversed so the curve runs from (0, 0) to (1, 1).
    tp = scores_in.size - np.searchsorted(np.sort(scores_in), thresholds, side="left")
    fp = scores_out.size - np.searchsorted(np.sort(scores_out), thresholds, side="left")
    tpr = np.concatenate([[0.0], tp[::-1] / scores_in.size])
    fpr = np.concatenate([[0.0], fp[::-1] / scores_out.size])
    return Roc(scores_in, scores_out, fpr, tpr, groups_in, groups_out)


def _auc(scores_in: np.ndarray, scores_out: np.ndarray) -> float:
    """P[score_in > score_out] + P[tie] / 2, via ranks (Mann-Whitney U)."""
    ranks = rankdata(np.concatenate([scores_in, scores_out]))
    n_in, n_out = scores_in.size, scores_out.size
    return float((ranks[:n_in].sum() - n_in * (n_in + 1) / 2) / (n_in * n_out))


def _tpr_at(scores_in: np.ndarray, scores_out: np.ndarray, fpr: float) -> float:
    """Largest TPR at a threshold whose FPR is at most `fpr` (a threshold strictly above that many non-members)."""
    allowed = int(np.floor(fpr * scores_out.size))
    out_desc = np.sort(scores_out)[::-1]
    if allowed >= out_desc.size:
        return 1.0
    return float((scores_in > out_desc[allowed]).mean())
