import tempfile
from pathlib import Path

import pytest
import torch

from lmaudit.audit import AuditConfig
from lmaudit.bugs import Bug, NoClip, NoiseTooSmall
from lmaudit.canaries import gradient_canaries, make_canaries
from lmaudit.train import TINY_MODEL, TrainConfig, finetune, load_lora, lora_params

CLAIMED = 1.0
AUDIT = AuditConfig(m=1000, seed=5)


def white_box_bound(bug: Bug | None) -> float:
    cfg = TrainConfig(
        model_name=TINY_MODEL,
        lora_rank=4,
        lora_alpha=8,
        device="cpu",
        physical_batch_size=8,
        epsilon=CLAIMED,
        epochs=4,
        batch_size=32,
        bug=bug,
    )
    n_params = sum(p.numel() for p in lora_params(load_lora(cfg)).values())
    canaries = gradient_canaries(
        make_canaries(AUDIT.m, AUDIT.seed), n_params=n_params, magnitude=AUDIT.gradient_magnitude * cfg.clip_norm
    )
    train = torch.randint(0, 1000, (64, 16), generator=torch.Generator().manual_seed(0))
    with tempfile.TemporaryDirectory() as out:
        trained = finetune(cfg, train, Path(out), canaries=canaries)
    assert trained.record.epsilon_prv == pytest.approx(CLAIMED, abs=0.05)
    assert trained.canary_scores is not None
    return AUDIT.bound(trained.canary_scores, canaries.included, delta=cfg.delta)


@pytest.mark.parametrize(
    ("bug", "flagged"),
    [(None, False), (NoClip(), True), (NoiseTooSmall(0.1), True)],
    ids=["correct", "no_clip", "noise_too_small"],
)
def test_white_box_audit_flags_planted_bugs_and_passes_the_correct_run(bug, flagged):
    bound = white_box_bound(bug)
    print(f"{bug}: white-box bound {bound:.3f} at claimed epsilon {CLAIMED}")
    assert (bound > CLAIMED) == flagged
