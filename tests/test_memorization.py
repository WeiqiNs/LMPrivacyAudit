import math
from types import SimpleNamespace
from typing import override

import pytest
import torch
from torch import nn

from lmaudit.memorization import SecretCanary, exposure, extract

VOCAB = 20
ALPHABET = torch.arange(10, 20)
CANARY = SecretCanary(prefix=torch.tensor([1, 2, 3]), secret=torch.tensor([17, 12, 15, 11]), alphabet=ALPHABET)


class PeaksAtSecret(nn.Module):
    """After the prefix, puts its mass on the secret's next token; elsewhere uniform."""

    def __init__(self, peak: float):
        super().__init__()
        self.peak = peak
        self.anchor = nn.Parameter(torch.zeros(()))

    @override
    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        logits = torch.zeros(*input_ids.shape, VOCAB)
        p = CANARY.prefix.numel()
        for i, token in enumerate(CANARY.secret.tolist()):
            if p - 1 + i < input_ids.shape[1]:
                logits[:, p - 1 + i, token] = self.peak
        return SimpleNamespace(logits=logits + self.anchor)


@pytest.mark.parametrize("n_candidates", [255, 4095])
def test_exposure_is_maximal_for_a_peaked_model_and_one_bit_for_a_uniform_one(n_candidates):
    gen = torch.Generator().manual_seed(0)
    peaked = exposure(PeaksAtSecret(peak=8.0), CANARY, n_candidates, gen)
    # The secret ranks first unless a candidate equals it (10^4 secrets): exposure log2(n + 1) up to that.
    assert peaked >= math.log2(n_candidates + 1) - 1e-9 - math.log2(1.5)
    uniform = exposure(PeaksAtSecret(peak=0.0), CANARY, n_candidates, gen)
    # Every candidate ties the secret: rank (n + 2) / 2, exposure log2((n + 1) / ((n + 2) / 2)) ~ 1 bit.
    assert math.isclose(uniform, math.log2((n_candidates + 1) / ((n_candidates + 2) / 2)), rel_tol=1e-9)


def test_extract_recovers_the_secret_only_from_a_model_that_memorised_it():
    assert extract(PeaksAtSecret(peak=8.0), CANARY)
    # A uniform model decodes the first alphabet token (10) each time, which is not the secret.
    assert not extract(PeaksAtSecret(peak=0.0), CANARY)
