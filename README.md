# LMPrivacyAudit

Privacy auditing that catches broken DP implementations. A small language model (Pythia-160M) is fine-tuned with
LoRA adapters, first without DP to show that it leaks its training data, then with a hand-written DP-SGD. One-run
canary audits, a black-box one and a white-box one, then turn each training run into an empirical lower bound on
its epsilon. Deliberately planted DP bugs should push that bound above the epsilon the accountant claims.

## The attacks in plain language

- **Membership inference.** Given a text chunk, guess whether it was in the fine-tuning set. A model is more
  confident on text it trained on, so a low loss suggests "member". The *reference attack* subtracts the base
  model's loss, so a chunk that is easy for any model does not look like a member.
- **LiRA.** Train many models, each on a random half of the data. For each chunk, learn what its score looks like
  when it was in training and when it was not, then ask which of the two the target model's score fits better.
- **Canary audits.** Plant m fake records ("canaries"), each included by a coin flip. After training, guess which
  coins came up heads. Under epsilon-DP no attacker can guess much better than a coin biased by
  e^epsilon / (1 + e^epsilon), so many correct guesses prove that the run is *not* epsilon-DP. The black-box version
  plants random token sequences and reads the final model. The white-box version plants gradients directly and
  reads every noisy gradient DP-SGD releases.
- **Exposure and extraction.** Insert a secret (an 8-digit number after a fixed prefix) r times. Exposure measures
  how far the true secret ranks above random candidates under the model. Extraction asks whether greedy decoding
  reproduces it.

## Data

The fine-tuning text is BBC News articles from June 2024 (`RealTimeData/bbc_news_alltime`, config `2024-06`).
Pythia was trained on the Pile, collected up to 2020, so none of this text was in pretraining.

Members and non-members are split **uniformly at random by document** (`lmaudit.data.build_corpus`). Many LLM
membership benchmarks split members and non-members by time or by source. A blind classifier that never queries
the model can then tell the two sets apart from the distribution shift alone, and the reported attack success is
not privacy leakage (Duan et al. 2024; Das et al., "Blind Baselines Beat Membership Inference Attacks for Foundation
Models"; Meeus et al., SoK on membership inference for LLMs). Splitting one snapshot at random makes members and
non-members identically distributed. Splitting by document rather than by chunk keeps the chunks of one article on
one side, so an attack cannot win by recognising the article.

## DP-SGD and accounting

`lmaudit.dp.dp_sgd_step` computes per-sample gradients of the LoRA parameters with `torch.func.vmap(grad(...))`,
clips each to norm C, sums them over fixed-size micro-batches, adds N(0, sigma^2 C^2) and divides by the
**expected** batch size qN. Batches are Poisson-sampled. The noise multiplier is calibrated so that Opacus's PRV
accountant reports the target epsilon at delta = 1e-5. RDP is reported only for comparison. The privacy unit is one
chunk; see [THREAT_MODEL.md](THREAT_MODEL.md). Hyperparameter tuning is not accounted for.

The planted bugs are in `lmaudit.bugs`; `TrainConfig.bug` selects one.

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
the empirical epsilon against the accountant's epsilon with the line y = x (`hero.png`), log-log ROC curves
(`roc.png`), perplexity against epsilon (`perplexity.png`), and exposure against the repeat count (`exposure.png`).
TPR at 0.1% FPR is reported only with at least 10,000 non-members, and every rate carries a bootstrap CI.

## What this does not show

- A bound below the claimed epsilon does not show that an implementation is correct. One-run audits are loose,
  especially black-box ones, and the bound is capped by the number of canaries and guesses.
- The accountant's epsilon is not the privacy of a document, a user or a repeated secret: those are groups of
  records, protected only at the group level.
- Hyperparameter search leaks too and is not accounted for.
- Only LoRA fine-tuning of a 160M model is covered: no full-parameter DP and no larger models.
- The multi-run audit of Jagielski et al. (2020) is not implemented, and LiRA uses one pool, not several seeds.

## Related projects

The secure-aggregation and federated side of private training lives in
[NIVA](https://github.com/WeiqiNs/NIVA) and [VerifiedFedDP](https://github.com/WeiqiNs/VerifiedFedDP).
