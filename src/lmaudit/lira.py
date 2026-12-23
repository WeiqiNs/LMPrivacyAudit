"""Likelihood-ratio attack (LiRA, Carlini et al. 2022) from one pool of models.

Each of K models trains on its own random half of the pool, so every model is a target for the others and a shadow
for the rest: for a target, each example's "in" and "out" score distributions are fitted on the other K - 1 models.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm  # pyright: ignore[reportMissingTypeStubs]  scipy ships no stubs

from lmaudit.attacks import loss_score
from lmaudit.metrics import Interval, Roc, percentile_interval, roc
from lmaudit.train import TrainConfig, finetune


@dataclass(frozen=True, slots=True)
class LiraPool:
    inclusion: np.ndarray  # bool (K, n): model k trained on example j
    scores: np.ndarray  # (K, n): model k's mean token log-prob on example j


@dataclass(frozen=True, slots=True)
class GaussianFit:
    mu_in: np.ndarray
    mu_out: np.ndarray
    # One standard deviation per side, pooled over examples: with few shadows, per-example variances are too noisy
    # (Carlini et al.'s "global variance" variant).
    sigma_in: float
    sigma_out: float


def train_lira_pool(k: int, cfg: TrainConfig, pool: torch.Tensor, out_dir: Path) -> LiraPool:
    if k < 3:
        raise ValueError(f"LiRA needs at least 3 models (a target and shadows on both sides), got {k}")
    n = pool.shape[0]
    rng = np.random.default_rng(cfg.seed)
    inclusion = np.stack([rng.permutation(n) < n // 2 for _ in range(k)])
    scores = np.empty((k, n))
    for i in range(k):
        trained = finetune(replace(cfg, seed=cfg.seed + i), pool[torch.from_numpy(inclusion[i])], out_dir / f"m{i}")
        scores[i] = loss_score(trained.model, pool).numpy()
        del trained
    return LiraPool(inclusion=inclusion, scores=scores)


def fit_gaussians(pool: LiraPool, target: int) -> GaussianFit:
    """Per-example in/out means over the shadows (every model but `target`). A side no shadow saw gets NaN: with
    K - 1 shadows, about 2^-(K-2) of the examples have no "in" or no "out" model, and no mean can be fitted."""
    shadow = np.arange(pool.scores.shape[0]) != target
    inc, sc = pool.inclusion[shadow], pool.scores[shadow]
    with np.errstate(invalid="ignore"):
        mu_in = (sc * inc).sum(0) / inc.sum(0)
        mu_out = (sc * ~inc).sum(0) / (~inc).sum(0)
    return GaussianFit(
        mu_in=mu_in,
        mu_out=mu_out,
        sigma_in=float((sc - mu_in)[inc].std()),
        sigma_out=float((sc - mu_out)[~inc].std()),
    )


def lira_scores(pool: LiraPool, target: int, *, online: bool) -> np.ndarray:
    """Online: log-likelihood ratio of in vs out. Offline: how far above the out distribution the score sits.
    NaN for an example whose needed side (both for online, "out" for offline) has no shadow model."""
    fit = fit_gaussians(pool, target)
    x = pool.scores[target]
    if online:
        return norm.logpdf(x, fit.mu_in, fit.sigma_in) - norm.logpdf(x, fit.mu_out, fit.sigma_out)
    return norm.logcdf(x, fit.mu_out, fit.sigma_out)


def lira_roc(
    pool: LiraPool,
    target: int,
    *,
    online: bool,
    documents: np.ndarray | None = None,
    examples: np.ndarray | None = None,
) -> Roc:
    """`documents` gives each pool example's document, so the bootstrap resamples documents. Examples that cannot be
    scored (see `lira_scores`) are left out, members and non-members alike, as are those outside the mask `examples`."""
    scores = lira_scores(pool, target, online=online)
    scored = ~np.isnan(scores)
    if examples is not None:
        scored &= examples
    scores, member = scores[scored], pool.inclusion[target][scored]
    documents = None if documents is None else documents[scored]
    if documents is None:
        return roc(scores[member], scores[~member])
    return roc(scores[member], scores[~member], groups_in=documents[member], groups_out=documents[~member])


@dataclass(frozen=True, slots=True)
class AttackSummary:
    auc: Interval
    tpr_at_1pct: Interval


@dataclass(frozen=True, slots=True)
class LiraSummary:
    online: AttackSummary
    offline: AttackSummary
    online_minus_offline: AttackSummary


def summarise_lira(pool: LiraPool, documents: np.ndarray, *, n_boot: int = 1000, seed: int = 0) -> LiraSummary:
    """Each attack's metrics averaged over every model as the target, with 95% document-bootstrap intervals.

    Both attacks are scored on the same examples (those with shadows on both sides), and every resample of the
    documents is applied to all targets and both attacks, so the interval of the difference is a paired one."""
    curves: list[tuple[Roc, Roc]] = []
    for target in range(pool.scores.shape[0]):
        fit = fit_gaussians(pool, target)
        both = ~np.isnan(fit.mu_in) & ~np.isnan(fit.mu_out)
        online, offline = (
            lira_roc(pool, target, online=online, documents=documents, examples=both) for online in (True, False)
        )
        curves.append((online, offline))

    def metrics(copies: np.ndarray | None) -> np.ndarray:
        """(attack, metric): AUC and TPR at 1% FPR, averaged over targets."""
        values = [
            [(r.auc, r.tpr_at(0.01)) for r in (pair if copies is None else [c.resampled(copies) for c in pair])]
            for pair in curves
        ]
        return np.mean(values, axis=0)

    rng = np.random.default_rng(seed)
    n_docs = int(documents.max()) + 1
    present = np.unique(documents)
    draws = np.stack([metrics(np.bincount(rng.choice(present, present.size), minlength=n_docs)) for _ in range(n_boot)])
    point = metrics(None)

    def attack(value: np.ndarray, resampled: np.ndarray) -> AttackSummary:
        return AttackSummary(*(percentile_interval(float(value[i]), resampled[:, i]) for i in range(2)))

    return LiraSummary(
        online=attack(point[0], draws[:, 0]),
        offline=attack(point[1], draws[:, 1]),
        online_minus_offline=attack(point[0] - point[1], draws[:, 0] - draws[:, 1]),
    )
