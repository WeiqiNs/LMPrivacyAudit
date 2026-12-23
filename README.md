# LMPrivacyAudit

Privacy auditing that catches broken DP implementations. A small language model (Pythia-160M) is fine-tuned with
LoRA adapters, first without DP to show that it leaks its training data, then with a hand-written DP-SGD. One-run
canary audits, a black-box one and a white-box one, then turn each training run into an empirical lower bound on
its epsilon. The white-box audit catches three of four deliberately planted DP bugs: each run claims ε ≈ 1, and the
audit proves ε > 2 at 95% confidence.

## The attacks in plain language

- **Membership inference.** Given a text chunk, guess whether it was in the fine-tuning set. A model is more
  confident on text it trained on, so a low loss suggests "member". The *reference attack* subtracts the base
  model's loss, so a chunk that is easy for any model does not look like a member.
- **LiRA.** Train many models, each on a random half of the chunks. For each chunk, learn what its score looks like
  when it was in training and when it was not, then ask which of the two the target model's score fits better.
- **Canary audits.** Plant m records ("canaries"), each included by a coin flip. After training, guess which
  coins came up heads. Under epsilon-DP no attacker can guess much better than a coin biased by
  e^epsilon / (1 + e^epsilon), so many correct guesses prove that the run is *not* epsilon-DP. The black-box version
  plants real news chunks, one from each of 1,000 documents held out of the member/non-member split, and reads
  the final model. The white-box version plants gradients directly and reads every noisy gradient DP-SGD releases.
- **Exposure and extraction.** Insert a secret (an 8-digit number after a fixed prefix) r times. Exposure measures
  how far the true secret ranks above random candidates under the model. Extraction asks whether greedy decoding,
  restricted to digits, reproduces it.

## Results

Pythia-160M, LoRA rank 16, BBC News June 2024, 1,000 input and 1,000 gradient canaries, δ = 1e-5, one seed; the
full command [below](#running) took about 37 minutes on one RTX 5080. The epsilon bounds are 95% lower bounds from
the one-run audit; the AUC intervals are 95% document-level bootstrap intervals.

![Empirical against accountant epsilon](figures/hero.png)

| run | accountant ε (PRV) | black-box ε ≥ | white-box ε ≥ | MIA AUC [95% CI] | perplexity |
|---|---|---|---|---|---|
| no DP | ∞ | 1.71 | – | 0.882 [0.864, 0.899] | 29.0 |
| DP | 7.99 | 0.00 | 0.30 | 0.527 [0.510, 0.544] | 37.5 |
| DP | 3.99 | 0.00 | 0.20 | 0.524 [0.506, 0.541] | 37.8 |
| DP | 2.00 | 0.00 | 0.08 | 0.523 [0.506, 0.539] | 38.3 |
| DP | 0.99 | 0.00 | 0.04 | 0.524 [0.507, 0.540] | 38.8 |
| bug: no clipping | 0.99 | 0.00 | **2.12** | 0.570 [0.549, 0.589] | 34.7 |
| bug: noise 10× too small | 0.99 | 0.00 | **2.18** | 0.581 [0.560, 0.602] | 34.5 |
| bug: noise scaled by realised batch | 0.99 | 0.10 | **2.90** | 0.643 [0.624, 0.665] | 33.1 |
| bug: fixed batches accounted as Poisson | 0.99 | 0.00 | 0.08 | 0.523 [0.506, 0.539] | 38.8 |

- **The white-box audit catches three of the four planted bugs**, with bounds of 2.1 to 2.9. Correct
  runs stay well below the line (at most 0.30 at a claimed 8).
- **The black-box audit is loose**, as expected: it detects leakage without DP (ε ≥ 1.71) but not the bugs, even
  where the membership-inference AUC visibly rises (0.64 for mis-scaled noise).
- **DP removes most measurable leakage at every ε tried**: AUC falls from 0.88 to about 0.52, at a perplexity cost
  of 29.0 to 37.5–38.8. The curves for ε = 1 to 8 are nearly indistinguishable at this scale.
- **A small offset remains under DP**: AUC ≈ 0.524 at every ε, and the document-level intervals still exclude 0.5.
  It does not move with ε, which suggests the fixed document split rather than leakage that DP controls. All runs
  share one seed, so that is weak evidence; several splits and seeds would settle it.
- **The fixed-batch bug is not detected.** The summed-gradient statistic sees the same signal under shuffling as
  under Poisson sampling; catching it needs a dedicated audit (Chua et al. 2024).
- LiRA with 8 models: at ε = ∞, AUC 0.950 (offline, TPR@1% FPR 0.27 [0.22, 0.35]) and 0.963 (online, TPR@1% FPR
  0.38 [0.29, 0.48]). At ε = 8, AUC 0.49 to 0.53. Examples that no shadow model can score (up to 1.7%) are left out.
- Exposure of a secret inserted r times without DP: 5.1 bits at r = 1, and the 13.3-bit maximum (rank 1 of 10,000
  candidates) at r = 4 and 16. Greedy decoding extracts it only at r = 16.

## What this does not show

- A bound below the claimed epsilon does not show that an implementation is correct. One-run audits are loose,
  especially black-box ones, and the bound is capped by the number of canaries and guesses.
- The accountant's epsilon is not the privacy of a document, a user or a repeated secret: those are groups of
  records, protected only at the group level.
- The source republishes articles: 20% of non-member chunks match a member chunk, distorting every
  membership result above.
- Hyperparameter search leaks too and is not accounted for.
- Only LoRA fine-tuning of a 160M model is covered: no full-parameter DP and no larger models.
- The multi-run audit of Jagielski et al. (2020) is not implemented, and LiRA uses one pool, not several seeds.

## Running

```sh
uv sync --group dev
uv run pytest                                  # CPU tests on the tiny random GPT-NeoX
uv run pytest -m gpu                           # short GPU checks on Pythia-160M
uv run lmaudit run --preset tiny --out runs/tiny --epsilons inf 2   # CPU smoke run
uv run lmaudit run --preset pythia --out runs/pythia \
    --epsilons inf 8 4 2 1 \
    --bugs NO_CLIP "NOISE_TOO_SMALL(0.1)" NOISE_SCALED_BY_REALISED_BATCH FIXED_BATCH_ACCOUNTED_AS_POISSON \
    --bug-epsilon 1 --exposure 1 4 16 --lira 8 --lira-epsilons inf 8
uv run lmaudit report runs/pythia
uv run python scripts/plots.py runs/pythia --out figures
```

Every run is seeded and writes JSON under `--out`; `scripts/plots.py` reads only those files. The figures are:
the empirical epsilon against the accountant's, without the ε = ∞ run (`hero.png`), log-log ROC curves
(`roc.png`), perplexity against epsilon (`perplexity.png`), and exposure against the repeat count (`exposure.png`).
TPR at 0.1% FPR is reported only with at least 10,000 non-members, and every rate carries a 95% bootstrap CI that
resamples whole documents: membership is assigned per document and chunks of one document are correlated.

## Data

The fine-tuning text is BBC News articles from June 2024 (`RealTimeData/bbc_news_alltime`, config `2024-06`).
Pythia was trained on the Pile, collected up to 2020, so none of this text was in pretraining.

Members and non-members are split **uniformly at random by document** (`lmaudit.data.build_corpus`). Many LLM
membership benchmarks split members and non-members by time or by source. A blind classifier that never queries the
model can then tell the two sets apart from the distribution shift alone, and the reported attack success is not
privacy leakage (Duan et al. 2024; Das et al., "Blind Baselines Beat Membership Inference Attacks for Foundation
Models"; Meeus et al., SoK on membership inference for LLMs). Splitting one snapshot at random makes members and
non-members identically distributed. Splitting by document keeps the chunks of one copy of an article on one side. LiRA is the exception: it re-splits the pooled chunks for each model.

## DP-SGD and accounting

`lmaudit.dp.dp_sgd_step` computes per-sample gradients of the LoRA parameters with `torch.func.vmap(grad(...))`,
clips each to norm C, sums them over fixed-size micro-batches, adds N(0, sigma^2 C^2) and divides by the
**expected** batch size qN. Batches are Poisson-sampled. The noise multiplier is calibrated so that Opacus's PRV
accountant reports the target epsilon at delta = 1e-5. RDP is reported only for comparison. The privacy unit is one
chunk; see [THREAT_MODEL.md](THREAT_MODEL.md). Hyperparameter tuning is not accounted for.

The planted bugs are in `lmaudit.bugs`; `TrainConfig.bug` selects one.

## Related projects

The secure-aggregation side of private training lives in [NIVA](https://github.com/WeiqiNs/NIVA): clients send
encrypted inputs with validity proofs, and a server sums the valid ones without reading them.
