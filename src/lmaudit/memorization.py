"""Secret-sharer exposure and extraction of an inserted secret (Carlini et al. 2019).

These run without DP and insert a canary several times, so they measure memorisation of a repeated record: under
DP, r copies are protected only at the group-privacy level r * epsilon.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from lmaudit.attacks import token_logprobs


@dataclass(frozen=True, slots=True)
class SecretCanary:
    """`prefix` followed by `secret`, a sequence drawn uniformly from `alphabet`."""

    prefix: torch.Tensor
    secret: torch.Tensor
    alphabet: torch.Tensor

    @property
    def tokens(self) -> torch.Tensor:
        return torch.cat([self.prefix, self.secret])


def make_secret_canary(
    prefix: torch.Tensor, *, alphabet: torch.Tensor, length: int, generator: torch.Generator
) -> SecretCanary:
    return SecretCanary(prefix=prefix, secret=_random_secrets(alphabet, length, 1, generator)[0], alphabet=alphabet)


def exposure(model: nn.Module, canary: SecretCanary, n_candidates: int, generator: torch.Generator) -> float:
    """log2(n_candidates + 1) - log2(rank of the secret among random candidates by the model's log-likelihood).

    Ties count half, so a model indifferent to the secret has exposure ~1 bit.
    """
    candidates = _random_secrets(canary.alphabet, canary.secret.numel(), n_candidates, generator)
    secrets = torch.cat([canary.secret[None], candidates])
    prefixes = canary.prefix.expand(secrets.shape[0], -1)
    logp = token_logprobs(model, torch.cat([prefixes, secrets], dim=1))[:, canary.prefix.numel() - 1 :].sum(1)
    true, others = logp[0], logp[1:]
    rank = 1 + (others > true).sum().item() + (others == true).sum().item() / 2
    return math.log2(n_candidates + 1) - math.log2(rank)


@torch.no_grad()
def extract(model: nn.Module, canary: SecretCanary) -> bool:
    """Whether greedy decoding over the alphabet, from the prefix, reproduces the secret."""
    device = next(model.parameters()).device
    ids = canary.prefix.to(device)
    alphabet = canary.alphabet.to(device)
    for _ in range(canary.secret.numel()):
        logits: torch.Tensor = model(input_ids=ids[None]).logits[0, -1]
        ids = torch.cat([ids, alphabet[logits[alphabet].argmax()][None]])
    return bool((ids[canary.prefix.numel() :].cpu() == canary.secret).all())


def _random_secrets(alphabet: torch.Tensor, length: int, n: int, generator: torch.Generator) -> torch.Tensor:
    return alphabet[torch.randint(0, alphabet.numel(), (n, length), generator=generator)]
