"""Audit canaries: each is included in training by its own fair coin and, when included, appears exactly once.

The one-run audit's guarantee rests on those coins being independent and uniform, so they come from one seeded
generator and nothing else decides inclusion.
"""

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class Canaries:
    included: np.ndarray  # bool, shape (m,)
    seed: int

    @property
    def m(self) -> int:
        return self.included.size


def make_canaries(m: int, seed: int) -> Canaries:
    if m < 1:
        raise ValueError(f"need at least one canary, got m={m}")
    return Canaries(included=np.random.default_rng(seed).random(m) < 0.5, seed=seed)


def input_canary_tokens(canaries: Canaries, *, vocab_size: int, length: int) -> torch.Tensor:
    """Uniformly random token sequences, shape (m, length): text no other record resembles."""
    gen = torch.Generator().manual_seed(canaries.seed + 1)
    return torch.randint(0, vocab_size, (canaries.m, length), generator=gen)


@dataclass(frozen=True, slots=True)
class GradientCanaries:
    """Dirac gradient canaries: canary i is the per-sample gradient `magnitude * e_coords[i]`."""

    coords: torch.Tensor  # distinct flat parameter coordinates, shape (m,)
    included: np.ndarray
    magnitude: float
    included_coords: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "included_coords", self.coords[torch.from_numpy(self.included)])

    @property
    def m(self) -> int:
        return self.coords.numel()


def gradient_canaries(canaries: Canaries, *, n_params: int, magnitude: float) -> GradientCanaries:
    """Distinct coordinates of the flattened trainable parameters, one per canary."""
    if canaries.m > n_params:
        raise ValueError(f"{canaries.m} Dirac canaries need as many coordinates, the model has {n_params}")
    gen = torch.Generator().manual_seed(canaries.seed + 2)
    coords = torch.randperm(n_params, generator=gen)[: canaries.m]
    return GradientCanaries(coords=coords, included=canaries.included, magnitude=magnitude)
