# LMPrivacyAudit

[![CI](https://github.com/WeiqiNs/LMPrivacyAudit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/WeiqiNs/LMPrivacyAudit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Privacy auditing that catches broken DP implementations. A small language model (Pythia-160M) is fine-tuned with
LoRA adapters, first without DP to show that it leaks its training data, then with a hand-written DP-SGD. One-run
canary audits, a black-box one and a white-box one, turn each training run into an empirical lower bound on its ε,
and deliberately planted DP bugs must push that bound above the ε the accountant claims.

## Results

The white-box audit proves that three of four buggy DP-SGD runs leak more than they claim, while every correct run
stays far below its claim.

![Audit lower bounds against claimed epsilon](figures/hero.png)

Pythia-160M, one seed, on one RTX 5080 (about 37 minutes for everything). ε bounds are 95% lower bounds from the
one-run audit; intervals are 95% document-level bootstrap intervals.

> **These numbers predate a data fix.** The source republishes articles: the June 2024 snapshot holds 3,449
> articles but only 2,142 distinct texts, and these runs split copies across sides, so 19% of non-member chunks
> matched a member chunk and 17% of member chunks were trained 2 to 4 times. The corpus is now deduplicated before
> the split (no identical chunk crosses it); the tables will be regenerated on the deduplicated corpus.

| run | accountant ε (PRV) | black-box ε ≥ | white-box ε ≥ | MIA AUC [95% CI] | TPR at 1% FPR | perplexity |
|---|---|---|---|---|---|---|
| no DP | ∞ | 1.71 | – | 0.882 [0.864, 0.899] | 4.8% [2.3, 8.3] | 29.0 |
| DP | 7.99 | 0.00 | 0.30 | 0.527 [0.510, 0.544] | 1.2% [0.8, 1.7] | 37.5 |
| DP | 3.99 | 0.00 | 0.20 | 0.524 [0.506, 0.541] | 1.3% [0.7, 1.8] | 37.8 |
| DP | 2.00 | 0.00 | 0.08 | 0.523 [0.506, 0.539] | 1.4% [0.7, 1.7] | 38.3 |
| DP | 0.99 | 0.00 | 0.04 | 0.524 [0.507, 0.540] | 0.9% [0.5, 1.6] | 38.8 |
| bug: no clipping | 0.99 | 0.00 | **2.12** | 0.570 [0.549, 0.589] | 1.5% [0.8, 2.1] | 34.7 |
| bug: noise 10× too small | 0.99 | 0.00 | **2.18** | 0.581 [0.560, 0.602] | 1.6% [1.0, 2.0] | 34.5 |
| bug: noise scaled by realised batch | 0.99 | 0.10 | **2.90** | 0.643 [0.624, 0.665] | 1.6% [1.1, 2.4] | 33.1 |
| bug: fixed batches, Poisson accounting | 0.99 | 0.00 | 0.08 | 0.523 [0.506, 0.539] | 1.0% [0.6, 1.4] | 38.8 |

- **Three of four bugs caught:** each claims ε ≈ 1 and the white-box audit proves ε ≥ 2.1 to 2.9. Correct runs stay
  at most 0.30 at a claimed 8.
- **The black-box audit is loose**, as expected: it detects leakage without DP (ε ≥ 1.71) but none of the bugs, even
  where the attack AUC visibly rises (0.64 for mis-scaled noise).
- **DP removes most measurable leakage at every ε tried:** AUC falls from 0.88 to about 0.52 and TPR at 1% false
  positives from 4.8% to about 1%, at a perplexity cost of 29.0 to 37.5–38.8.
- **A small offset remains under DP:** AUC ≈ 0.524 at every ε, with intervals that exclude 0.5. It does not move with
  ε (or with the fixed-batch bug), so it does not behave like leakage DP controls. Duplicated articles (above) are
  one candidate cause: a chunk trained several times is protected only as a group. The deduplicated rerun and
  several seeds would settle it.
- **The fixed-batch bug is not detected:** the summed-gradient statistic sees the same signal under shuffling as
  under Poisson sampling; catching it needs a dedicated audit (Chua et al., ICML 2024).
- **LiRA** with 8 models: at no DP, AUC 0.96 online (TPR at 1% FPR 38% [29, 48]) and 0.95 offline (27% [22, 35]);
  at ε = 8, AUC 0.49 to 0.53. Chunks that no shadow model trained on, or that every one did, are left out (up to 2%).
  LiRA splits its pool by chunk, not by document, so these numbers are not comparable with the document-split rows.

![Membership inference ROC](figures/roc.png) ![Exposure of an inserted secret](figures/exposure.png)

## The attacks in plain language

- **Membership inference.** Given a text chunk, guess whether it was in the fine-tuning set. A model is more
  confident on text it trained on, so a low loss suggests "member". The *reference attack* subtracts the base
  model's loss, so a chunk that is easy for any model does not look like a member.
- **LiRA.** Train many models, each on a random half of the data. For each chunk, learn what its score looks like
  when it was in training and when it was not, then ask which of the two the target model's score fits better.
- **Canary audits.** Plant m records ("canaries"), each included by a coin flip. After training, guess which coins
  came up heads. Under ε-DP no attacker can guess much better than a coin biased by e^ε / (1 + e^ε), so many correct
  guesses prove the run is *not* ε-DP. The black-box version plants real news chunks, one from each of 1,000
  documents held out of the member/non-member split, and reads the final model. The white-box version plants
  gradients directly and reads every noisy gradient DP-SGD releases.
- **Exposure and extraction.** Insert a secret (an 8-digit number after a fixed prefix) r times. Exposure measures
  how far the true secret ranks above 10,000 random candidates; extraction asks whether greedy decoding reproduces it.

## Setup

| | |
|---|---|
| model | Pythia-160M, LoRA rank 16, α 32, on the attention and MLP projections |
| data | BBC News, June 2024 (`RealTimeData/bbc_news_alltime`, config `2024-06`); 3,000 rows sampled (1,975 distinct articles), 128-token chunks |
| split | 1,000 canary documents (one chunk each); the rest split at random by document: 4,207 member chunks (744 documents), 4,334 non-member chunks (734 documents) |
| training | 3 epochs, learning rate 5e-4, batch 32 (expected, Poisson-sampled under DP), 582 DP steps, sample rate 0.0052 |
| DP-SGD | clip norm 1.0, δ = 1e-5, noise multipliers 0.478 / 0.591 / 0.721 / 0.884 for ε = 8 / 4 / 2 / 1 (PRV accountant) |
| audits | 1,000 input canaries and 1,000 gradient canaries (norm 10× the clip), each included with probability ½; 100 positive and 100 negative guesses fixed in advance |

Pythia was trained on the Pile (collected up to 2020), so none of this text was in pretraining. Members and
non-members are split **uniformly at random by document**: many LLM membership benchmarks split by time or source,
and a blind classifier can then win from the distribution shift alone (Duan et al. 2024; Das et al., "Blind
Baselines Beat Membership Inference Attacks for Foundation Models"; Meeus et al., SoK). Splitting by document keeps
an article's chunks on one side, so an attack cannot win by recognising the article.

`lmaudit.dp.dp_sgd_step` computes per-sample gradients of the LoRA parameters with `torch.func.vmap(grad(...))`,
clips each to norm C, sums over fixed-size micro-batches, adds N(0, σ²C²) and divides by the **expected** batch size
qN. The audit population is fixed before the canary coins are drawn, so q, the step count and σ do not depend on
them. The privacy unit is one chunk; see [`THREAT_MODEL.md`](THREAT_MODEL.md). Hyperparameter tuning is not
accounted for. The planted bugs are in `lmaudit.bugs`.

## Running

```sh
uv sync --group dev
uv run pytest                                  # CPU tests on a tiny random GPT-NeoX
uv run pytest -m gpu                           # short GPU checks on Pythia-160M
uv run lmaudit run --preset pythia --out runs/pythia \
    --epsilons inf 8 4 2 1 \
    --bugs NO_CLIP "NOISE_TOO_SMALL(0.1)" NOISE_SCALED_BY_REALISED_BATCH FIXED_BATCH_ACCOUNTED_AS_POISSON \
    --bug-epsilon 1 --exposure 1 4 16 --lira 8 --lira-epsilons inf 8
uv run lmaudit report runs/pythia
uv run python scripts/plots.py runs/pythia --out figures
```

Every run is seeded and writes JSON under `--out`; `scripts/plots.py` reads only those files. TPR at 0.1% FPR is
reported only with at least 10,000 non-members.

## What this does not show

- A bound below the claimed ε does not show that an implementation is correct. One-run audits are loose, especially
  black-box ones, and the bound is capped by the number of canaries and guesses.
- The accountant's ε is not the privacy of a document, a user or a repeated secret: those are groups of records,
  protected only at the group level.
- One seed and one member/non-member split; hyperparameter search is not accounted for.
- Only LoRA fine-tuning of a 160M model: no full-parameter DP and no larger models.

## Prior work

- One-run auditing: Steinke, Nasr and Jagielski, "Privacy Auditing with One (1) Training Run", NeurIPS 2023.
- Gradient canaries and tight auditing: Nasr et al., "Tight Auditing of Differentially Private Machine Learning",
  USENIX Security 2023.
- LiRA: Carlini et al., "Membership Inference Attacks From First Principles", IEEE S&P 2022.
- Exposure: Carlini et al., "The Secret Sharer", USENIX Security 2019.
- Shuffling against Poisson sampling: Chua et al., "How Private are DP-SGD Implementations?", ICML 2024.
- DP-SGD: Abadi et al., "Deep Learning with Differential Privacy", CCS 2016.

This project contributes an implementation, the planted-bug evaluation and its measurements, not a new method.

## Related projects

The secure-aggregation side of private training lives in [NIVA](https://github.com/WeiqiNs/NIVA), and attested
oblivious storage in [OblivTEE](https://github.com/WeiqiNs/OblivTEE).
