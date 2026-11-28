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
    """Per-example in/out means over the shadows (every model but `target`)."""
    shadow = np.arange(pool.scores.shape[0]) != target
    inc, sc = pool.inclusion[shadow], pool.scores[shadow]
    mu_in = (sc * inc).sum(0) / np.maximum(inc.sum(0), 1)
    mu_out = (sc * ~inc).sum(0) / np.maximum((~inc).sum(0), 1)
    return GaussianFit(
        mu_in=mu_in,
        mu_out=mu_out,
        sigma_in=float((sc - mu_in)[inc].std()),
        sigma_out=float((sc - mu_out)[~inc].std()),
    )


def lira_scores(pool: LiraPool, target: int, *, online: bool) -> np.ndarray:
    """Online: log-likelihood ratio of in vs out. Offline: how far above the out distribution the score sits."""
    fit = fit_gaussians(pool, target)
    x = pool.scores[target]
    if online:
        return norm.logpdf(x, fit.mu_in, fit.sigma_in) - norm.logpdf(x, fit.mu_out, fit.sigma_out)
    return norm.logcdf(x, fit.mu_out, fit.sigma_out)


def lira_roc(pool: LiraPool, target: int, *, online: bool, documents: np.ndarray | None = None) -> Roc:
    """`documents` gives each pool example's document, so the bootstrap resamples documents."""
    scores = lira_scores(pool, target, online=online)
    member = pool.inclusion[target]
    if documents is None:
        return roc(scores[member], scores[~member])
    return roc(scores[member], scores[~member], groups_in=documents[member], groups_out=documents[~member])
