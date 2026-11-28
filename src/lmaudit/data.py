"""Corpus loading with a document-level member/non-member split.

The split is drawn over documents, never over chunks: chunks of one document share topic, names and style, so a
chunk-level split would let an attack win by recognising a document rather than a training record, and a
time- or source-based split would let it win by recognising the distribution shift (Duan et al. 2024).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch
from datasets import load_dataset  # pyright: ignore[reportMissingTypeStubs]  datasets ships no stubs


@dataclass(frozen=True, slots=True)
class HfSource:
    """Documents from a Hugging Face dataset; `configs` name the monthly snapshots, all after the Pile (2020)."""

    dataset: str = "RealTimeData/bbc_news_alltime"
    configs: tuple[str, ...] = ("2024-06",)
    text_field: str = "content"


@dataclass(frozen=True, slots=True)
class SyntheticSource:
    """Random word documents, for CPU tests and smoke runs without a dataset download."""

    n_docs: int = 64
    words_per_doc: int = 200


Source = HfSource | SyntheticSource


@dataclass(frozen=True, slots=True)
class CorpusConfig:
    source: Source = field(default_factory=HfSource)
    chunk_len: int = 128
    max_docs: int = 400
    member_fraction: float = 0.5
    seed: int = 0


class Tokenizer(Protocol):
    def __call__(self, text: str) -> dict[str, list[int]]: ...


@dataclass(frozen=True, slots=True)
class Corpus:
    """Token chunks of shape (n, chunk_len); `*_doc` gives each chunk's document index."""

    members: torch.Tensor
    non_members: torch.Tensor
    member_doc: np.ndarray
    non_member_doc: np.ndarray


def fetch_documents(source: Source, *, max_docs: int, seed: int) -> list[str]:
    match source:
        case HfSource(dataset=dataset, configs=configs, text_field=text_field):
            docs: list[str] = []
            for config in configs:
                rows = load_dataset(dataset, config, split="train")
                docs.extend(str(text) for text in rows[text_field] if text)
            rng = np.random.default_rng(seed)
            picked = rng.permutation(len(docs))[:max_docs]
            return [docs[i] for i in picked]
        case SyntheticSource(n_docs=n_docs, words_per_doc=words_per_doc):
            rng = np.random.default_rng(seed)
            vocab = [f"w{i}" for i in range(500)]
            return [" ".join(rng.choice(vocab, size=words_per_doc)) for _ in range(min(n_docs, max_docs))]


def build_corpus(documents: Sequence[str], tokenizer: Tokenizer, cfg: CorpusConfig) -> Corpus:
    rng = np.random.default_rng(cfg.seed)
    is_member = rng.permutation(len(documents)) < round(cfg.member_fraction * len(documents))
    chunks: list[list[list[int]]] = [_chunk(tokenizer(doc)["input_ids"], cfg.chunk_len) for doc in documents]
    return Corpus(
        members=_stack(chunks, is_member, cfg.chunk_len),
        non_members=_stack(chunks, ~is_member, cfg.chunk_len),
        member_doc=_doc_ids(chunks, is_member),
        non_member_doc=_doc_ids(chunks, ~is_member),
    )


def load_corpus(cfg: CorpusConfig, tokenizer: Tokenizer) -> Corpus:
    return build_corpus(fetch_documents(cfg.source, max_docs=cfg.max_docs, seed=cfg.seed), tokenizer, cfg)


def _chunk(ids: list[int], length: int) -> list[list[int]]:
    """Non-overlapping chunks; the tail shorter than `length` is dropped so every record has the same size."""
    return [ids[i : i + length] for i in range(0, len(ids) - length + 1, length)]


def _stack(chunks: list[list[list[int]]], keep: np.ndarray, length: int) -> torch.Tensor:
    rows = [c for doc, k in zip(chunks, keep, strict=True) if k for c in doc]
    return torch.tensor(rows, dtype=torch.long).reshape(len(rows), length)


def _doc_ids(chunks: list[list[list[int]]], keep: np.ndarray) -> np.ndarray:
    return np.array([i for i, (doc, k) in enumerate(zip(chunks, keep, strict=True)) if k for _ in doc], dtype=np.int64)
