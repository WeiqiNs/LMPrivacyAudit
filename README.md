# LMPrivacyAudit

[![CI](https://github.com/WeiqiNs/LMPrivacyAudit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/WeiqiNs/LMPrivacyAudit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Privacy auditing that catches broken DP training. Pythia-160M is fine-tuned on news articles with LoRA, with and
without a hand-written DP-SGD. Each run is then attacked, and the attack's success gives a lower bound on the ε the
run really provides. A bound above the claimed ε proves the implementation is broken.

## Results

The audit catches three of four planted DP bugs in every one of five seeds, and never flags correct code.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/hero-dark.svg">
  <img alt="Audit lower bounds against claimed ε, one dot per seed: correct code stays below its claim, and three of four planted bugs exceed theirs in 5 of 5 seeds" src="figures/hero-light.svg" width="100%">
</picture>

| run | claimed ε | white-box ε ≥ | black-box ε ≥ | attack AUC [95% CI] | perplexity |
|---|---|---|---|---|---|
| no DP | ∞ | – | 3.02 | 0.976 [0.973, 0.978] | 32.3 |
| DP | 8 | 0.23 | 0.04 | 0.532 [0.519, 0.545] | 36.2 |
| DP | 4 | 0.12 | 0.01 | 0.527 [0.513, 0.542] | 36.6 |
| DP | 2 | 0.05 | 0.00 | 0.524 [0.509, 0.538] | 37.0 |
| DP | 1 | 0.01 | 0.01 | 0.520 [0.505, 0.534] | 37.4 |
| bug: noise scaled by realised batch | 1 | **3.00** | 0.62 | 0.651 [0.643, 0.658] | 33.0 |
| bug: noise 10× too small | 1 | **2.09** | 0.25 | 0.588 [0.576, 0.600] | 34.0 |
| bug: no clipping | 1 | **2.08** | 0.28 | 0.585 [0.571, 0.598] | 34.1 |
| bug: fixed batches, Poisson accounting | 1 | 0.01 | 0.00 | 0.520 [0.506, 0.534] | 37.4 |

Means over five seeds, each with its own data split, noise and canaries. Each run's ε bound holds with 95%
confidence; AUC intervals are for the mean over seeds, and 0.5 is guessing.

- **Without DP the model leaks heavily.** The attack finds 25% of members at 1% false positives, and an 8-digit
  secret seen 16 times is extracted in all five seeds.
- **DP removes most of the leak, not all.** A small one remains at every ε, which DP permits: it bounds leakage, and
  only per chunk, while an article spans several.
- **The fixed-batch bug goes undetected.** This audit sees the same signal under fixed and Poisson batches.
- **The black-box audit misses every bug.** It sees only the final model, not each noisy gradient.
- **LiRA, a stronger attack using 16 models, identifies nearly every member without DP** (AUC above 0.999). At ε = 8 it
  drops to 0.546 [0.542, 0.551] offline and 0.511 [0.506, 0.517] online. It splits by chunk, not by article, so these
  numbers are not comparable with the table.

## How it works

- **Membership inference** guesses whether a text chunk was trained on, from how much fine-tuning lowered its loss.
- **LiRA** trains many models on random halves of the data and learns, per chunk, how its loss looks when it was
  trained on and when it was not. *Offline* uses only the second.
- **Canary audits** plant 1,000 records, each included by a coin flip, and guess the coins after training. Under ε-DP
  each guess is right with probability at most e^ε / (1 + e^ε), so too many right guesses disprove the claim. The
  black-box audit plants news chunks; the white-box audit plants gradients and reads every noisy gradient released.

| | |
|---|---|
| model | Pythia-160M, LoRA rank 16, α 32 |
| data | BBC News, June 2024: 2,142 distinct articles in 128-token chunks, all newer than Pythia's training data |
| split | by article: 1,000 for canaries (one chunk each), the rest half members, half non-members (about 2,400 chunks each) |
| training | 3 epochs, batch 32 (Poisson-sampled under DP), learning rate 5e-4 |
| DP-SGD | clip norm 1.0, δ = 1e-5, PRV accountant; the privacy unit is one chunk |

Exact copies of an article are removed before the split; about 0.2% of non-member chunks still share half their text
with a member. Splitting at random by article keeps an attack from winning on topic or date alone. See
[`THREAT_MODEL.md`](THREAT_MODEL.md) for what each adversary sees.

## Running

```sh
uv sync --group dev
uv run pytest            # CPU, tiny random model
uv run pytest -m gpu     # short check on Pythia-160M
uv run lmaudit run --out runs/pythia --seeds 0 10 20 30 40 --epsilons inf 8 4 2 1 \
    --bugs NO_CLIP "NOISE_TOO_SMALL(0.1)" NOISE_SCALED_BY_REALISED_BATCH FIXED_BATCH_ACCOUNTED_AS_POISSON \
    --exposure 1 4 16 --lira 16
uv run lmaudit report runs/pythia
uv run python scripts/plots.py runs/pythia --out figures
```

The full run takes about 1.5 hours on an RTX 5080.

## Limits

- A bound below the claim does not show that an implementation is correct.
- A document, a person or a repeated secret spans several records, so its protection is weaker than ε.
- Hyperparameter tuning is not accounted for, and only LoRA on a 160M model was tested.

## Prior work

The methods are not new; the implementation and the planted-bug evaluation are.

- One-run audit: Steinke, Nasr and Jagielski, "Privacy Auditing with One (1) Training Run", NeurIPS 2023.
- Gradient canaries: Nasr et al., "Tight Auditing of Differentially Private Machine Learning", USENIX Security 2023.
- LiRA: Carlini et al., "Membership Inference Attacks From First Principles", IEEE S&P 2022.
- Secret extraction: Carlini et al., "The Secret Sharer", USENIX Security 2019.
- Fixed against Poisson batches: Chua et al., "How Private are DP-SGD Implementations?", ICML 2024.
- DP-SGD: Abadi et al., "Deep Learning with Differential Privacy", CCS 2016.

Related: [NIVA](https://github.com/WeiqiNs/NIVA) (secure aggregation) and
[OblivTEE](https://github.com/WeiqiNs/OblivTEE) (oblivious storage).
