"""DP-SGD over LoRA parameters with per-sample gradients from `torch.func`, and its privacy accounting."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import torch
from opacus.accountants import PRVAccountant, RDPAccountant  # pyright: ignore[reportMissingTypeStubs]  no stubs
from opacus.accountants.utils import get_noise_multiplier  # pyright: ignore[reportMissingTypeStubs]  no stubs
from torch import nn
from torch.func import functional_call, grad, vmap

from lmaudit.bugs import Bug, FixedBatchAccountedAsPoisson, NoClip, NoiseScaledByRealisedBatch, NoiseTooSmall

type Params = dict[str, torch.Tensor]


def poisson_batches(n: int, q: float, generator: torch.Generator) -> Iterator[torch.Tensor]:
    """Endless Poisson-sampled batches: each step includes each of the `n` records independently with prob `q`."""
    while True:
        yield torch.nonzero(torch.rand(n, generator=generator) < q).flatten()


def per_sample_grads(model: nn.Module, params: Params, ids: torch.Tensor) -> Params:
    """Gradient of each row's mean next-token loss w.r.t. `params`; every tensor gets a leading batch dim."""

    def loss(p: Params, row: torch.Tensor) -> torch.Tensor:
        out = functional_call(model, p, (), {"input_ids": row[None], "labels": row[None]})
        return out.loss

    detached = {name: p.detach() for name, p in params.items()}
    return vmap(grad(loss), in_dims=(None, 0))(detached, ids)


@dataclass(frozen=True, slots=True)
class DiracBatch:
    """Gradient canaries sampled into one step: each is a per-sample gradient `magnitude * e_coord` on the
    flattened parameters (Nasr et al. 2023), clipped like every other per-sample gradient."""

    coords: torch.Tensor
    magnitude: float


def dp_sgd_step(
    model: nn.Module,
    params: Params,
    batch: torch.Tensor,
    *,
    clip_norm: float,
    noise_multiplier: float,
    expected_batch_size: float,
    generator: torch.Generator,
    physical_batch_size: int = 16,
    canaries: DiracBatch | None = None,
    bug: Bug | None = None,
) -> Params:
    """The privatised gradient (sum of clipped per-sample gradients + N(0, sigma^2 C^2)) / (q N).

    Dividing by the expected batch size `q N`, not the realised one, keeps the batch size out of the release: the
    realised size depends on which records were sampled. An empty batch therefore yields pure noise. Gradient
    `canaries` join the sum after clipping and before the noise, exactly where a sampled record's gradient does.
    """
    device = next(iter(params.values())).device
    summed = {name: torch.zeros_like(p) for name, p in params.items()}
    for start in range(0, batch.shape[0], physical_batch_size):
        ids, weight = _pad(batch[start : start + physical_batch_size].to(device), physical_batch_size)
        grads = per_sample_grads(model, params, ids)
        norms = torch.stack([g.flatten(1).norm(dim=1) for g in grads.values()]).norm(dim=0)
        # The padding rows get weight 0; a fixed micro-batch shape keeps vmap from retracing per batch size.
        scale = weight * _clip_scale(norms, clip_norm, bug)
        for name, g in grads.items():
            summed[name] += torch.einsum("b,b...->...", scale, g)
    flat = torch.cat([s.flatten() for s in summed.values()])
    realised = batch.shape[0]
    if canaries is not None:
        norm = torch.full((canaries.coords.numel(),), canaries.magnitude, device=device)
        flat[canaries.coords.to(device)] += norm * _clip_scale(norm, clip_norm, bug)
        realised += canaries.coords.numel()
    std = _noise_std(noise_multiplier * clip_norm, realised, bug)
    if std > 0:
        flat += torch.normal(0.0, std, flat.shape, generator=generator, device=device)
    return _unflatten(flat / expected_batch_size, summed)


def _clip_scale(norms: torch.Tensor, clip_norm: float, bug: Bug | None) -> torch.Tensor:
    match bug:
        case NoClip():
            return torch.ones_like(norms)
        case None | NoiseScaledByRealisedBatch() | FixedBatchAccountedAsPoisson() | NoiseTooSmall():
            return (clip_norm / (norms + 1e-6)).clamp(max=1.0)


def _noise_std(std: float, realised: int, bug: Bug | None) -> float:
    match bug:
        case NoiseScaledByRealisedBatch():
            return std / max(realised, 1)
        case NoiseTooSmall(factor=factor):
            return std * factor
        case None | NoClip() | FixedBatchAccountedAsPoisson():
            return std


def _pad(ids: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    weight = torch.zeros(size, device=ids.device)
    weight[: ids.shape[0]] = 1.0
    padded = torch.zeros(size, ids.shape[1], dtype=ids.dtype, device=ids.device)
    padded[: ids.shape[0]] = ids
    return padded, weight


def _unflatten(flat: torch.Tensor, like: Params) -> Params:
    out: Params = {}
    offset = 0
    for name, p in like.items():
        out[name] = flat[offset : offset + p.numel()].view_as(p)
        offset += p.numel()
    return out


@dataclass(frozen=True, slots=True)
class Accountant:
    """Privacy of `steps` Poisson-subsampled Gaussian steps. PRV is the reported one; RDP is for comparison."""

    kind: Literal["prv", "rdp"]
    noise_multiplier: float
    sample_rate: float
    steps: int

    def epsilon(self, delta: float) -> float:
        accountant = PRVAccountant() if self.kind == "prv" else RDPAccountant()
        accountant.history = [(self.noise_multiplier, self.sample_rate, self.steps)]
        return float(accountant.get_epsilon(delta))


def calibrate_noise(*, epsilon: float, delta: float, sample_rate: float, steps: int) -> float:
    """The noise multiplier at which the PRV accountant reports `epsilon` after `steps` steps."""
    return float(
        get_noise_multiplier(
            target_epsilon=epsilon, target_delta=delta, sample_rate=sample_rate, steps=steps, accountant="prv"
        )
    )
