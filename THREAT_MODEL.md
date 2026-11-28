# Threat model

## Privacy unit

One training record: a token chunk of `CorpusConfig.chunk_len` tokens, or one gradient canary. The accountant
(`lmaudit.dp.Accountant`, PRV; RDP for comparison) bounds the influence of adding or removing one record. A
document spans several chunks, so a document is protected only as a group of its chunks. The exposure experiment
repeats a secret r times and is therefore a group-privacy measurement, run without DP.

Hyperparameter tuning (LoRA rank, epochs, learning rate, clip norm) is **not** accounted for. The reported epsilon
covers one training run with fixed hyperparameters.

## Adversaries

| Audit / attack | What the adversary sees | What it does |
|---|---|---|
| Membership inference (`attacks.py`) | the final model's token log-probs, and the base model | scores each chunk by loss, by loss minus the base model's loss (reference attack), or by Min-K% prob |
| LiRA (`lira.py`) | the final model, plus K - 1 shadow models trained on random halves of the same pool | fits per-example in/out Gaussians of the score and takes a likelihood ratio |
| Black-box audit (`audit.py`) | the final model and the base model | scores real-text input canaries (one chunk from each of m held-out documents) with the reference attack |
| White-box audit (`train._train_dp`) | every privatised gradient that DP-SGD releases, i.e. the threat model the accountant covers | scores each Dirac gradient canary by the sum over steps of the released gradient at its coordinate |

The white-box adversary is the strongest the DP-SGD guarantee allows: the accountant composes over all steps, so
it bounds an adversary that sees all of them. A black-box adversary sees only the final model, so its bound is
expected to be lower.

## Audit procedure (checklist)

1. Fix the audit before training: `AuditConfig` holds the canary count `m`, the canary seed, the guess counts
   `k_pos` and `k_neg`, and the confidence. Do not change them after looking at scores.
2. Draw one independent fair coin per canary (`make_canaries`). Nothing else decides inclusion.
3. Insert each included input canary exactly once into the training set. Add each included gradient canary as one
   record: it is Poisson-sampled like any record, clipped like any per-sample gradient, and joins the sum before
   noise.
4. Fix N before drawing the canary coins: members plus every canary, included or not. The sampling rate
   `batch_size / N`, the step count and the noise then do not depend on the coins, as the audit theorem requires.
5. Train once with the claimed epsilon.
6. Score all m canaries, guess "in" for the `k_pos` highest and "out" for the `k_neg` lowest, and count correct
   guesses.
7. Convert the count to an epsilon lower bound (Steinke, Nasr, Jagielski 2023, Theorem 5.2 / Algorithm 2) at the
   fixed confidence and the run's delta.
8. A bound above the claimed epsilon is evidence that the implementation does not meet its claim. A bound below
   it is **not** evidence that the claim holds: one-run audits are loose.
