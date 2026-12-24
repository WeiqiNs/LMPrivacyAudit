"""LoRA fine-tuning of a causal LM, without DP (AdamW) or with DP-SGD."""

import itertools
import json
import math
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM

from lmaudit.bugs import (
    Bug,
    FixedBatchAccountedAsPoisson,
    NoClip,
    NoiseScaledByRealisedBatch,
    NoiseTooSmall,
    bug_name,
)
from lmaudit.canaries import GradientCanaries
from lmaudit.dp import Accountant, DiracBatch, calibrate_noise, dp_sgd_step, poisson_batches

TINY_MODEL = "hf-internal-testing/tiny-random-GPTNeoXForCausalLM"
PYTHIA_160M = "EleutherAI/pythia-160m"


@dataclass(frozen=True, slots=True)
class TrainConfig:
    model_name: str = PYTHIA_160M
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: tuple[str, ...] = ("query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h")
    epochs: int = 3
    lr: float = 5e-4
    batch_size: int = 32
    seed: int = 0
    device: str = "cuda"
    # None trains without DP; a float is the target epsilon the noise multiplier is calibrated to.
    epsilon: float | None = None
    # A planted implementation bug; the accountant still reports the epsilon of the correct algorithm.
    bug: Bug | None = None
    delta: float = 1e-5
    clip_norm: float = 1.0
    physical_batch_size: int = 16


@dataclass(frozen=True, slots=True)
class RunRecord:
    config: TrainConfig
    n_train: int
    steps: int
    seconds: float
    # Zero noise and infinite epsilon for a non-DP run.
    noise_multiplier: float
    sample_rate: float
    epsilon_prv: float
    epsilon_rdp: float
    # Mini-batch losses of a non-DP run; a DP run releases only noisy gradients, so it logs none.
    losses: list[float]

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["config"]["bug"] = bug_name(self.config.bug)
        _ = path.write_text(json.dumps(data, indent=2))


def load_base(cfg: TrainConfig) -> nn.Module:
    model: nn.Module = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, dtype=torch.float32, attn_implementation="eager", device_map=cfg.device
    )
    return model.eval()


def load_lora(cfg: TrainConfig) -> nn.Module:
    _ = torch.manual_seed(cfg.seed)
    lora = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        target_modules=list(cfg.target_modules),
    )
    model: nn.Module = get_peft_model(load_base(cfg), lora)
    # eval() everywhere: LoRA dropout is 0 and the base model's dropout is off, so a step is deterministic.
    return model.eval()


def lora_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


@dataclass(frozen=True, slots=True)
class Trained:
    model: nn.Module
    record: RunRecord
    # White-box score of each gradient canary: the sum over steps of the released gradient at its coordinate.
    canary_scores: np.ndarray | None


def finetune(
    cfg: TrainConfig,
    train: torch.Tensor,
    out_dir: Path,
    *,
    canaries: GradientCanaries | None = None,
    population: int | None = None,
) -> Trained:
    """Fine-tune LoRA adapters on `train` chunks; writes `out_dir/run.json`.

    With `cfg.epsilon` set, trains with DP-SGD: Poisson sampling at rate `q = batch_size / population` for
    `epochs / q` steps, the noise multiplier calibrated so the PRV accountant reports `cfg.epsilon` at `cfg.delta`.
    The privacy unit is one record: a row of `train` or an included gradient canary. An audit must pass a
    `population` fixed before its canary coins are drawn, so that q, the step count and the noise do not depend on
    how many canaries were included; it defaults to the actual record count.
    """
    model = load_lora(cfg)
    params = lora_params(model)
    optimizer = torch.optim.AdamW(params.values(), lr=cfg.lr)
    generator = torch.Generator().manual_seed(cfg.seed)
    start = time.perf_counter()
    if cfg.epsilon is None:
        if canaries is not None:
            raise ValueError("gradient canaries audit DP-SGD; a non-DP run has no privatised gradient to score")
        losses = _train_plain(model, optimizer, train, cfg, generator)
        steps, sigma, q, eps_prv, eps_rdp, scores = len(losses), 0.0, 0.0, math.inf, math.inf, None
    else:
        n_records = train.shape[0] + (0 if canaries is None else int(canaries.included.sum()))
        population = n_records if population is None else population
        if population < n_records:
            raise ValueError(f"population {population} is smaller than the {n_records} records trained on")
        if cfg.batch_size > population:
            raise ValueError(f"batch size {cfg.batch_size} exceeds the population {population}: q would exceed 1")
        q = cfg.batch_size / population
        steps = round(cfg.epochs / q)
        sigma = calibrate_noise(epsilon=cfg.epsilon, delta=cfg.delta, sample_rate=q, steps=steps)
        batches = itertools.islice(_batches(n_records, q, cfg, generator), steps)
        scores = _train_dp(model, optimizer, train, batches, canaries, cfg=cfg, sigma=sigma, q=q, population=population)
        eps_prv = Accountant("prv", sigma, q, steps).epsilon(cfg.delta)
        eps_rdp = Accountant("rdp", sigma, q, steps).epsilon(cfg.delta)
        losses = []
    record = RunRecord(
        config=cfg,
        n_train=train.shape[0],
        steps=steps,
        seconds=time.perf_counter() - start,
        noise_multiplier=sigma,
        sample_rate=q,
        epsilon_prv=eps_prv,
        epsilon_rdp=eps_rdp,
        losses=losses,
    )
    record.write(out_dir / "run.json")
    return Trained(model, record, scores)


def _train_plain(
    model: nn.Module, optimizer: torch.optim.Optimizer, train: torch.Tensor, cfg: TrainConfig, gen: torch.Generator
) -> list[float]:
    losses: list[float] = []
    for _ in range(cfg.epochs):
        for batch in train[torch.randperm(train.shape[0], generator=gen)].split(cfg.batch_size):
            ids = batch.to(cfg.device)
            loss: torch.Tensor = model(input_ids=ids, labels=ids).loss
            optimizer.zero_grad()
            _ = loss.backward()
            _ = optimizer.step()
            losses.append(loss.item())
    return losses


def _batches(n: int, q: float, cfg: TrainConfig, gen: torch.Generator) -> Iterator[torch.Tensor]:
    match cfg.bug:
        case FixedBatchAccountedAsPoisson():
            size = max(1, round(q * n))
            while True:
                yield from torch.randperm(n, generator=gen).split(size)
        case None | NoClip() | NoiseScaledByRealisedBatch() | NoiseTooSmall():
            yield from poisson_batches(n, q, gen)


def _train_dp(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train: torch.Tensor,
    batches: Iterable[torch.Tensor],
    canaries: GradientCanaries | None,
    *,
    cfg: TrainConfig,
    sigma: float,
    q: float,
    population: int,
) -> np.ndarray | None:
    """Records 0..n-1 are rows of `train`; records n.. are the included gradient canaries, in order."""
    params = lora_params(model)
    noise = torch.Generator(cfg.device).manual_seed(cfg.seed + 1)
    n = train.shape[0]
    scores = torch.zeros(0 if canaries is None else canaries.m, dtype=torch.float64)
    for batch in batches:
        dirac = None
        if canaries is not None:
            dirac = DiracBatch(coords=canaries.included_coords[batch[batch >= n] - n], magnitude=canaries.magnitude)
        grads = dp_sgd_step(
            model,
            params,
            train[batch[batch < n]],
            clip_norm=cfg.clip_norm,
            noise_multiplier=sigma,
            expected_batch_size=q * population,
            generator=noise,
            physical_batch_size=cfg.physical_batch_size,
            canaries=dirac,
            bug=cfg.bug,
        )
        if canaries is not None:
            released = torch.cat([g.flatten() for g in grads.values()])
            scores += released[canaries.coords.to(released.device)].double().cpu()
        for name, p in params.items():
            p.grad = grads[name]
        _ = optimizer.step()
    return None if canaries is None else scores.numpy()
