import itertools
import math
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from opacus import GradSampleModule
from scipy.optimize import brentq
from scipy.stats import binom, chisquare, norm

from lmaudit import train as train_module
from lmaudit.bugs import FixedBatchAccountedAsPoisson, NoiseScaledByRealisedBatch, NoiseTooSmall
from lmaudit.canaries import gradient_canaries, make_canaries
from lmaudit.dp import Accountant, DiracBatch, dp_sgd_step, per_sample_grads, poisson_batches
from lmaudit.train import TINY_MODEL, TrainConfig, _batches, finetune, load_lora, lora_params

CPU = TrainConfig(model_name=TINY_MODEL, lora_rank=4, lora_alpha=8, device="cpu", physical_batch_size=4)


@pytest.fixture(scope="module")
def model():
    return load_lora(CPU)


@pytest.fixture
def batch():
    return torch.randint(0, 1000, (6, 12), generator=torch.Generator().manual_seed(1))


def loop_grads(model, ids):
    params = lora_params(model)
    rows = []
    for row in ids:
        loss = model(input_ids=row[None], labels=row[None]).loss
        rows.append(dict(zip(params, torch.autograd.grad(loss, list(params.values())), strict=True)))
    return {name: torch.stack([r[name] for r in rows]) for name in params}


def test_per_sample_grads_match_a_loop_and_opacus(batch):
    model = load_lora(CPU)  # Opacus hooks the module in place, so it gets its own copy.
    # LoRA B starts at zero, which zeroes A's gradient; perturb B so every parameter's gradient is exercised.
    with torch.no_grad():
        for name, p in lora_params(model).items():
            if "lora_B" in name:
                p.normal_(0, 0.1)
    ours = per_sample_grads(model, lora_params(model), batch)
    loop = loop_grads(model, batch)

    gsm = GradSampleModule(model, loss_reduction="sum")
    gsm.train()  # Opacus records activations only in training mode; every dropout probability is 0.
    logits = gsm(input_ids=batch).logits
    per_row = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), batch[:, 1:], reduction="none").mean(1)
    per_row.sum().backward()
    opacus = {name: p.grad_sample for name, p in gsm.named_parameters() if p.requires_grad}  # pyright: ignore[reportAttributeAccessIssue]  set by Opacus hooks
    gsm._close()

    assert all(ours[name].abs().sum() > 0 for name in ours)
    for name in ours:
        torch.testing.assert_close(ours[name], loop[name], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(ours[name], opacus["_module." + name], atol=1e-5, rtol=1e-4)


def test_without_noise_or_clipping_the_step_is_the_sum_over_the_expected_batch(model, batch):
    params = lora_params(model)
    out = dp_sgd_step(
        model,
        params,
        batch,
        clip_norm=math.inf,
        noise_multiplier=0.0,
        expected_batch_size=10.0,
        generator=torch.Generator(),
        physical_batch_size=4,
    )
    loop = loop_grads(model, batch)
    for name in params:
        # 6 rows over micro-batches of 4 exercises the padded tail; dividing by 10 (not 6) is the expected size.
        torch.testing.assert_close(out[name], loop[name].sum(0) / 10.0, atol=1e-6, rtol=1e-5)


def test_every_per_sample_gradient_is_clipped_to_the_norm(model, batch):
    params = lora_params(model)
    loop = loop_grads(model, batch)
    norms = torch.stack([g.flatten(1).norm(dim=1) for g in loop.values()]).norm(dim=0)
    clip = float(norms.min()) / 2  # every row exceeds the clip norm
    # One row per step, no noise, expected size 1: the release is that row's clipped gradient.
    for i in range(batch.shape[0]):
        out = dp_sgd_step(
            model,
            params,
            batch[i : i + 1],
            clip_norm=clip,
            noise_multiplier=0.0,
            expected_batch_size=1.0,
            generator=torch.Generator(),
        )
        flat = torch.cat([g.flatten() for g in out.values()])
        assert flat.norm() <= clip * (1 + 1e-5)
        assert flat.norm() >= clip * (1 - 1e-4)


def test_an_empty_batch_releases_pure_noise(model):
    params = lora_params(model)
    sigma, clip, expected = 2.0, 0.5, 8.0
    out = dp_sgd_step(
        model,
        params,
        torch.empty(0, 12, dtype=torch.long),
        clip_norm=clip,
        noise_multiplier=sigma,
        expected_batch_size=expected,
        generator=torch.Generator().manual_seed(0),
    )
    flat = torch.cat([g.flatten() for g in out.values()])
    assert flat.numel() == sum(p.numel() for p in params.values())
    # Mean 0 and std sigma * C / (q N) = 0.125 over ~2.5k coordinates.
    assert abs(flat.mean().item()) < 0.01
    assert abs(flat.std().item() - sigma * clip / expected) < 0.005


@pytest.mark.parametrize(
    "sampler",
    [poisson_batches, lambda n, q, gen: _batches(n, q, CPU, gen)],
    ids=["poisson_batches", "the batches a correct run trains on"],
)
def test_poisson_batch_sizes_are_binomial(sampler):
    gen = torch.Generator().manual_seed(0)
    sizes = [len(b) for _, b in zip(range(4000), sampler(20, 0.1, gen), strict=False)]
    observed = torch.bincount(torch.tensor(sizes), minlength=21).numpy()
    expected = binom.pmf(range(21), 20, 0.1) * len(sizes)
    # Pool the sparse tail (>= 6) into one cell so the chi-square approximation holds.
    obs = [*observed[:6], observed[6:].sum()]
    exp = [*expected[:6], expected[6:].sum()]
    assert chisquare(obs, exp).pvalue > 0.01


def gaussian_mechanism_epsilon(sigma, delta):
    """Exact epsilon of one Gaussian mechanism with sensitivity 1 (Balle & Wang 2018, Theorem 8)."""

    def delta_at(eps):
        return norm.cdf(-eps * sigma + 1 / (2 * sigma)) - math.exp(eps) * norm.cdf(-eps * sigma - 1 / (2 * sigma))

    root, _ = brentq(lambda eps: delta_at(eps) - delta, 0.0, 50.0, full_output=True)
    return float(root)


def test_prv_matches_the_exact_gaussian_mechanism_and_rdp_is_looser():
    exact = gaussian_mechanism_epsilon(1.0, 1e-5)
    prv = Accountant("prv", noise_multiplier=1.0, sample_rate=1.0, steps=1).epsilon(1e-5)
    rdp = Accountant("rdp", noise_multiplier=1.0, sample_rate=1.0, steps=1).epsilon(1e-5)
    assert abs(prv - exact) < 0.02
    assert rdp > prv


def test_finetune_calibrates_noise_to_the_target_epsilon(monkeypatch):
    # Spy on the mechanism itself, so the test ties what ran to what the accountant was told.
    realised: list[int] = []
    step = dp_sgd_step

    def spy(model, params, batch, **kwargs):
        realised.append(batch.shape[0])
        return step(model, params, batch, **kwargs)

    monkeypatch.setattr(train_module, "dp_sgd_step", spy)
    train = torch.randint(0, 1000, (40, 12), generator=torch.Generator().manual_seed(2))
    cfg = TrainConfig(
        model_name=TINY_MODEL,
        lora_rank=4,
        lora_alpha=8,
        device="cpu",
        physical_batch_size=4,
        epsilon=2.0,
        epochs=2,
        batch_size=8,
    )
    with tempfile.TemporaryDirectory() as out:
        trained = finetune(cfg, train, Path(out))
        model, record = trained.model, trained.record
        assert (Path(out) / "run.json").exists()
    assert record.steps == 10 and record.sample_rate == 0.2
    # The mechanism ran exactly the accounted steps, sampling at the accounted rate (mean q N = 8, sd about 0.8).
    assert len(realised) == record.steps
    assert abs(sum(realised) / len(realised) - 8) < 3
    assert record.noise_multiplier > 0
    assert abs(record.epsilon_prv - 2.0) < 0.05
    assert record.epsilon_rdp > record.epsilon_prv
    assert any(p.abs().sum() > 0 for name, p in lora_params(model).items() if "lora_B" in name)


def test_gradient_canaries_join_after_clipping_and_before_noise_and_division(model):
    params = lora_params(model)
    n_params = sum(p.numel() for p in params.values())
    coords = torch.tensor([3, 17, n_params - 1])
    clip, magnitude, expected = 0.5, 5.0, 4.0
    out = dp_sgd_step(
        model,
        params,
        torch.empty(0, 12, dtype=torch.long),
        clip_norm=clip,
        noise_multiplier=0.0,
        expected_batch_size=expected,
        generator=torch.Generator(),
        canaries=DiracBatch(coords=coords, magnitude=magnitude),
    )
    flat = torch.cat([g.flatten() for g in out.values()])
    # Each canary is clipped from 5 to C = 0.5, then divided by qN = 4; nothing else moves.
    torch.testing.assert_close(flat[coords], torch.full((3,), clip / expected))
    assert flat.count_nonzero() == 3


def test_the_audit_population_fixes_steps_and_noise_whatever_the_coins():
    cfg = replace(CPU, epsilon=2.0, epochs=1, batch_size=8)
    train = torch.randint(0, 1000, (24, 12), generator=torch.Generator().manual_seed(0))
    n_params = sum(p.numel() for p in lora_params(load_lora(cfg)).values())
    records = []
    for seed in (0, 1):  # 16 canaries; the two seeds include different numbers of them
        canaries = gradient_canaries(make_canaries(16, seed), n_params=n_params, magnitude=10.0)
        with tempfile.TemporaryDirectory() as out:
            records.append(finetune(cfg, train, Path(out), canaries=canaries, population=24 + 16).record)
    assert (
        len(
            {
                int(gradient_canaries(make_canaries(16, s), n_params=n_params, magnitude=1.0).included.sum())
                for s in (0, 1)
            }
        )
        == 2
    )
    assert records[0].steps == records[1].steps
    assert records[0].noise_multiplier == records[1].noise_multiplier
    assert records[0].sample_rate == 8 / 40


def test_fixed_batches_cover_every_record_once_per_epoch():
    cfg = replace(CPU, bug=FixedBatchAccountedAsPoisson())
    batches = list(itertools.islice(_batches(20, 0.25, cfg, torch.Generator().manual_seed(0)), 8))
    assert all(len(b) == 5 for b in batches)
    for epoch in (batches[:4], batches[4:]):
        assert sorted(torch.cat(epoch).tolist()) == list(range(20))


@pytest.mark.parametrize(("bug", "shrink"), [(None, False), (NoiseScaledByRealisedBatch(), True)])
def test_noise_does_not_depend_on_the_realised_batch_unless_that_bug_is_planted(model, batch, bug, shrink):
    # A clip norm of ~0 makes every record's contribution negligible, so the release is the noise alone.
    sigma, clip, expected = 2.0, 1e-9, 8.0
    out = dp_sgd_step(
        model,
        lora_params(model),
        batch,
        clip_norm=clip,
        noise_multiplier=sigma * 1e9,  # noise std sigma * clip_norm = 2.0
        expected_batch_size=expected,
        generator=torch.Generator().manual_seed(0),
        bug=bug,
    )
    flat = torch.cat([g.flatten() for g in out.values()])
    want = sigma / expected / (batch.shape[0] if shrink else 1)
    assert abs(flat.std().item() / want - 1) < 0.05


def test_only_lora_adapters_are_trained():
    names = list(lora_params(load_lora(CPU)))
    assert names and all("lora_A" in name or "lora_B" in name for name in names)


@pytest.mark.parametrize("factor", [-0.5, 1.0, 2.0])
def test_noise_too_small_refuses_factors_that_do_not_shrink_the_noise(factor):
    with pytest.raises(ValueError, match="factor"):
        NoiseTooSmall(factor)


def test_a_batch_larger_than_the_population_is_refused():
    train = torch.randint(0, 1000, (4, 12), generator=torch.Generator().manual_seed(2))
    cfg = replace(CPU, epsilon=2.0, batch_size=8)
    with tempfile.TemporaryDirectory() as out, pytest.raises(ValueError, match="exceeds the population"):
        _ = finetune(cfg, train, Path(out))
