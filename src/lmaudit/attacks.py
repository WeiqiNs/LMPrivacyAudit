"""Membership scores for token chunks: higher means "more likely a training member"."""

from collections.abc import Callable

import torch
from torch import nn

type Scorer = Callable[[nn.Module, torch.Tensor], torch.Tensor]


@torch.no_grad()
def token_logprobs(model: nn.Module, chunks: torch.Tensor, *, batch_size: int = 32) -> torch.Tensor:
    """Log-probability of each next token, shape (n, chunk_len - 1), computed on the model's device."""
    device = next(model.parameters()).device
    out: list[torch.Tensor] = []
    for batch in chunks.split(batch_size):
        ids = batch.to(device)
        logits: torch.Tensor = model(input_ids=ids).logits.float()
        logp = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        out.append(logp.cpu())
    return torch.cat(out) if out else torch.empty(0, chunks.shape[1] - 1)


def loss_score(model: nn.Module, chunks: torch.Tensor) -> torch.Tensor:
    """Negative mean token loss (Yeom et al. 2018)."""
    return token_logprobs(model, chunks).mean(-1)


def reference_score(ref_model: nn.Module) -> Scorer:
    """Target log-likelihood minus a reference model's, calibrating away how easy the text is (Carlini et al. 2021).

    The reference is the base model before fine-tuning, which never saw members or non-members.
    """

    def score(model: nn.Module, chunks: torch.Tensor) -> torch.Tensor:
        return loss_score(model, chunks) - loss_score(ref_model, chunks)

    return score


def min_k_prob(k: float) -> Scorer:
    """Mean of the lowest `k` fraction of token log-probs (Shi et al. 2024).

    A weak baseline here: it was designed to detect pretraining data without a reference model, and on fine-tuning
    data it is dominated by the reference attack.
    """

    def score(model: nn.Module, chunks: torch.Tensor) -> torch.Tensor:
        return _min_k_of(token_logprobs(model, chunks), k)

    return score


def _min_k_of(logprobs: torch.Tensor, k: float) -> torch.Tensor:
    n_lowest = max(1, int(k * logprobs.shape[-1]))
    return logprobs.topk(n_lowest, dim=-1, largest=False).values.mean(-1)
