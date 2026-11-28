import math
from types import SimpleNamespace
from typing import override

import torch
from torch import nn

from lmaudit.attacks import loss_score, min_k_prob, reference_score


class FixedLogits(nn.Module):
    """Returns the same next-token logits at every position: vocabulary of 3, logits (0, ln 2, ln 3)."""

    def __init__(self, logits: list[float]):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor(logits))

    @override
    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.logits.expand(*input_ids.shape, -1))


def test_min_k_prob_and_loss_score_match_hand_computed_log_probs():
    model = FixedLogits([0.0, math.log(2), math.log(3)])
    # Probabilities 1/6, 2/6, 3/6. Next tokens of [0, 2, 1, 0, 1] are 2, 1, 0, 1.
    chunks = torch.tensor([[0, 2, 1, 0, 1]])
    logp = [math.log(3 / 6), math.log(2 / 6), math.log(1 / 6), math.log(2 / 6)]

    # k = 0.5 keeps the 2 lowest of 4: log(1/6) and log(2/6).
    assert math.isclose(min_k_prob(0.5)(model, chunks).item(), (logp[2] + logp[1]) / 2, rel_tol=1e-6)
    assert math.isclose(min_k_prob(1.0)(model, chunks).item(), sum(logp) / 4, rel_tol=1e-6)
    assert math.isclose(loss_score(model, chunks).item(), sum(logp) / 4, rel_tol=1e-6)


def test_reference_score_subtracts_the_reference_log_likelihood():
    target = FixedLogits([0.0, 0.0, math.log(2)])  # token 2 has prob 1/2
    ref = FixedLogits([0.0, 0.0, 0.0])  # uniform, 1/3
    chunks = torch.tensor([[2, 2, 2]])
    assert math.isclose(reference_score(ref)(target, chunks).item(), math.log(1 / 2) - math.log(1 / 3), rel_tol=1e-6)
