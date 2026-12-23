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
from lmaudit.metrics import Roc, roc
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


def lira_roc(pool: LiraPool, target: int, *, online: bool, documents: np.ndarray | None = None) -> Roc:
    """`documents` gives each pool example's document, so the bootstrap resamples documents. Examples that cannot be
    scored (see `lira_scores`) are left out, members and non-members alike."""
    scores = lira_scores(pool, target, online=online)
    scored = ~np.isnan(scores)
    scores, member = scores[scored], pool.inclusion[target][scored]
    documents = None if documents is None else documents[scored]
    if documents is None:
        return roc(scores[member], scores[~member])
    return roc(scores[member], scores[~member], groups_in=documents[member], groups_out=documents[~member])
