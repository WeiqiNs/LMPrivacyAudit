"""Deliberately planted DP-SGD bugs, each a mistake seen in real implementations, for the audits to catch."""

from dataclasses import dataclass
from typing import assert_never


@dataclass(frozen=True, slots=True)
class NoClip:
    """Per-sample gradients are summed unclipped, so one record's influence is unbounded."""


@dataclass(frozen=True, slots=True)
class NoiseScaledByRealisedBatch:
    """Noise calibrated for the mean gradient (sigma C / |B|) is added to the sum, shrinking it by the batch size."""


@dataclass(frozen=True, slots=True)
class FixedBatchAccountedAsPoisson:
    """Shuffled fixed-size batches (each record exactly once per epoch) accounted as Poisson sampling."""


@dataclass(frozen=True, slots=True)
class NoiseTooSmall:
    """The noise standard deviation is multiplied by `factor` < 1."""

    factor: float


type Bug = NoClip | NoiseScaledByRealisedBatch | FixedBatchAccountedAsPoisson | NoiseTooSmall


def bug_name(bug: Bug | None) -> str:
    match bug:
        case None:
            return "none"
        case NoClip():
            return "NO_CLIP"
        case NoiseScaledByRealisedBatch():
            return "NOISE_SCALED_BY_REALISED_BATCH"
        case FixedBatchAccountedAsPoisson():
            return "FIXED_BATCH_ACCOUNTED_AS_POISSON"
        case NoiseTooSmall(factor=factor):
            return f"NOISE_TOO_SMALL({factor:g})"
        case _:
            assert_never(bug)
