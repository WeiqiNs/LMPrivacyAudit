"""The experiments behind the report. Each writes one JSON file; the plots read only those files."""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer

from lmaudit.attacks import loss_score, reference_score
from lmaudit.audit import AuditConfig
from lmaudit.bugs import Bug, bug_name
from lmaudit.canaries import gradient_canaries, make_canaries
from lmaudit.data import Corpus, CorpusConfig, SyntheticSource, load_corpus
from lmaudit.lira import AttackSummary, summarise_lira, train_lira_pool
from lmaudit.memorization import exposure, extract, make_secret_canary
from lmaudit.metrics import Interval, Roc, roc
from lmaudit.train import TINY_MODEL, TrainConfig, finetune, load_base, load_lora, lora_params

type Json = dict[str, Any]  # pyright: ignore[reportExplicitAny]  parsed JSON is dynamically typed
type Preset = Literal["tiny", "pythia"]


@dataclass(frozen=True, slots=True)
class Experiment:
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)


def preset(name: Preset, seed: int = 0) -> Experiment:
    """`seed` draws everything random: the document split, training and its noise, and the canary coins."""
    match name:
        case "pythia":
            return Experiment(
                corpus=CorpusConfig(max_docs=3000, canary_docs=1000, seed=seed),
                train=TrainConfig(seed=seed),
                audit=AuditConfig(seed=seed),
            )
        case "tiny":
            return Experiment(
                corpus=CorpusConfig(
                    source=SyntheticSource(n_docs=240, words_per_doc=100),
                    chunk_len=32,
                    max_docs=240,
                    canary_docs=200,
                    seed=seed,
                ),
                train=TrainConfig(
                    model_name=TINY_MODEL,
                    lora_rank=4,
                    lora_alpha=8,
                    device="cpu",
                    epochs=2,
                    batch_size=16,
                    physical_batch_size=8,
                    seed=seed,
                ),
                audit=AuditConfig(m=200, k_pos=20, k_neg=20, seed=seed),
            )


@dataclass(frozen=True, slots=True)
class RocSummary:
    auc: Interval
    tpr_at_1pct: Interval
    # Reported only with at least 10k non-members: below that, 0.1% FPR is a handful of examples.
    tpr_at_01pct: Interval | None
    fpr: list[float]
    tpr: list[float]


def summarise(curve: Roc) -> RocSummary:
    return RocSummary(
        auc=curve.auc_ci(),
        tpr_at_1pct=curve.tpr_at_ci(0.01),
        tpr_at_01pct=curve.tpr_at_ci(0.001) if curve.scores_out.size >= 10_000 else None,
        fpr=curve.fpr.tolist(),
        tpr=curve.tpr.tolist(),
    )


@dataclass(frozen=True, slots=True)
class AuditResult:
    claimed_epsilon: float  # inf for a non-DP run
    epsilon_prv: float
    epsilon_rdp: float
    bug: str
    black_box_epsilon: float
    white_box_epsilon: float | None  # None for a non-DP run, which has no privatised gradient
    mia: RocSummary
    perplexity: float  # on non-member chunks
    seconds: float


def write_json(path: Path, result: "AuditResult | ExposureResult | LiraResult") -> None:
    """Python's json writes an infinite epsilon (a non-DP run) as `Infinity`, which `json.loads` reads back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(asdict(result), indent=2))


def load_seeds(root: Path, kinds: Sequence[str]) -> dict[str, list[Json]]:
    """Results of the runs repeated per seed, keyed by run ("audit/eps_8") with one entry per seed."""
    runs: dict[str, list[Json]] = {}
    for kind in kinds:
        for path in sorted(root.glob(f"seed_*/{kind}/*/result.json")):
            runs.setdefault(f"{kind}/{path.parent.name}", []).append(json.loads(path.read_text()))
    return runs


class Context:
    """The corpus, tokenizer and base model shared by every run of one experiment."""

    def __init__(self, exp: Experiment):
        self.exp: Experiment = exp
        tokenizer = AutoTokenizer.from_pretrained(exp.train.model_name)
        self.corpus: Corpus = load_corpus(exp.corpus, tokenizer)
        self.base: nn.Module = load_base(exp.train)
        self.n_params: int = sum(p.numel() for p in lora_params(load_lora(exp.train)).values())


def audit_run(ctx: Context, epsilon: float | None, out: Path, *, bug: Bug | None = None) -> AuditResult:
    """One training run carrying both canary sets: input canaries (real chunks from the corpus's canary documents)
    for the black-box audit, gradient canaries for the white-box one. Their coins are independent, so each audit's
    guarantee holds with the other's canaries counted as ordinary records."""
    exp, corpus = ctx.exp, ctx.corpus
    if corpus.canaries.shape[0] != exp.audit.m:
        raise ValueError(f"the audit needs {exp.audit.m} canaries, the corpus holds {corpus.canaries.shape[0]}")
    cfg = replace(exp.train, epsilon=epsilon, bug=bug)
    inputs = make_canaries(exp.audit.m, exp.audit.seed)
    tokens = corpus.canaries
    grads = None
    if epsilon is not None:
        grads = gradient_canaries(
            make_canaries(exp.audit.m, exp.audit.seed + 1),
            n_params=ctx.n_params,
            magnitude=exp.audit.gradient_magnitude * cfg.clip_norm,
        )
    train = torch.cat([corpus.members, tokens[torch.from_numpy(inputs.included)]])
    # Every canary counted, included or not: fixed before the coins, so q, the steps and the noise are too.
    population = corpus.members.shape[0] + exp.audit.m + (0 if grads is None else grads.m)
    trained = finetune(cfg, train, out, canaries=grads, population=population)
    score = reference_score(ctx.base)
    model = trained.model
    black_box = exp.audit.bound(score(model, tokens).numpy(), inputs.included, delta=cfg.delta)
    white_box = None
    if grads is not None and trained.canary_scores is not None:
        white_box = exp.audit.bound(trained.canary_scores, grads.included, delta=cfg.delta)
    mia = roc(
        score(model, corpus.members).numpy(),
        score(model, corpus.non_members).numpy(),
        groups_in=corpus.member_doc,
        groups_out=corpus.non_member_doc,
    )
    result = AuditResult(
        claimed_epsilon=math.inf if epsilon is None else epsilon,
        epsilon_prv=trained.record.epsilon_prv,
        epsilon_rdp=trained.record.epsilon_rdp,
        bug=bug_name(bug),
        black_box_epsilon=black_box,
        white_box_epsilon=white_box,
        mia=summarise(mia),
        perplexity=math.exp(-loss_score(model, corpus.non_members).mean().item()),
        seconds=trained.record.seconds,
    )
    write_json(out / "result.json", result)
    return result


@dataclass(frozen=True, slots=True)
class ExposureResult:
    """Non-DP: a secret repeated r times is protected by DP only as a group of r records."""

    repeats: int
    exposure: float
    max_exposure: float
    extracted: bool


def exposure_run(ctx: Context, repeats: int, out: Path, *, n_candidates: int = 10_000) -> ExposureResult:
    gen = torch.Generator().manual_seed(ctx.exp.train.seed + repeats)
    prefix = ctx.corpus.non_members[0, : ctx.exp.corpus.chunk_len - 8]
    # Token ids 17..26 are the digits 0-9 in the GPT-NeoX tokenizer: the secret is an 8-digit number.
    alphabet = torch.arange(17, 27)
    canary = make_secret_canary(prefix, alphabet=alphabet, length=8, generator=gen)
    train = torch.cat([ctx.corpus.members, canary.tokens.expand(repeats, -1)])
    model = finetune(ctx.exp.train, train, out).model
    result = ExposureResult(
        repeats=repeats,
        exposure=exposure(model, canary, n_candidates, gen),
        max_exposure=math.log2(n_candidates + 1),
        extracted=extract(model, canary),
    )
    write_json(out / "result.json", result)
    return result


@dataclass(frozen=True, slots=True)
class LiraResult:
    claimed_epsilon: float
    models: int  # each one the target once
    online: AttackSummary
    offline: AttackSummary
    online_minus_offline: AttackSummary


def lira_run(ctx: Context, epsilon: float | None, k: int, out: Path) -> LiraResult:
    pool = torch.cat([ctx.corpus.members, ctx.corpus.non_members])
    lira = train_lira_pool(k, replace(ctx.exp.train, epsilon=epsilon), pool, out)
    documents = np.concatenate([ctx.corpus.member_doc, ctx.corpus.non_member_doc])
    np.savez(out / "pool.npz", inclusion=lira.inclusion, scores=lira.scores, documents=documents)
    summary = summarise_lira(lira, documents)
    result = LiraResult(
        claimed_epsilon=math.inf if epsilon is None else epsilon,
        models=k,
        online=summary.online,
        offline=summary.offline,
        online_minus_offline=summary.online_minus_offline,
    )
    write_json(out / "result.json", result)
    return result
