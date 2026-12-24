# Plan: LMPrivacyAudit

> Historical: the plan this project was built from. Some of it changed in the building (Dirac gradient canaries
> scored on the released gradient, the paper's binomial bound instead of Clopper-Pearson, different figures, and a
> fixed-batch bug the white-box audit does not catch); the README and THREAT_MODEL.md describe what exists.

Goal: privacy auditing that catches broken DP implementations. Fine-tune a small LM with LoRA, show that it leaks
its training data (membership inference, canary exposure), implement DP-SGD by hand, and audit it with one-run
canary audits in a black-box and a white-box version. The audits must also flag deliberately planted DP bugs. The
headline figure plots the empirical ε lower bound against the accountant's ε with a y=x line: correct runs fall
below the line, buggy runs above it.

Global constraints:
- Python 3.12 via uv; ruff, pyright strict, pytest (the same toolchain as OblivLib). PyTorch on CUDA 12.8 wheels
  (the RTX 5080 is sm_120). The model is Pythia-160M with LoRA adapters; LoRA dropout is 0.
- Data: text that is not in the Pile (post-2020, e.g. a recent Wikipedia or news dump with a documented cutoff).
  Members and non-members are split uniformly at random **at document level**, and the README explains why: this
  avoids the distribution-shift flaw of LLM MIA benchmarks (Duan et al. 2024; Das et al., blind baselines; Meeus et
  al., SoK).
- Accounting: the PRV accountant (Opacus), with RDP reported only for comparison. δ ≤ 1e-5. The privacy unit is one
  training chunk. Hyperparameter tuning is not accounted for, and the README says so.
- Every experiment is seeded and writes JSON. Plots are generated only from those JSON files.
- Tests run on CPU with `hf-internal-testing/tiny-random-GPTNeoXForCausalLM`. GPU tests are marked `-m gpu`.
- The machine and GPU are shared with another project. Keep GPU runs short, and run no multi-hour sweeps without
  the user's say-so.

### Task 1: the non-DP baseline leaks (first: if it doesn't, every DP curve is flat)
Files: `src/lmaudit/data.py`, `src/lmaudit/train.py`, `src/lmaudit/attacks.py`, `src/lmaudit/metrics.py`, tests.
Produces:
- `load_corpus(cfg) -> Corpus`, with document-level random member/non-member splits.
- `finetune(cfg, out_dir) -> RunRecord`, which trains without DP (plain AdamW).
- `loss_score`, `reference_score(ref_model)` (calibrated by the base Pythia), and `min_k_prob(k)`, labelled a weak
  baseline because it was designed for pretraining-data detection.
- `roc(in, out) -> Roc` with `auc`, `tpr_at(fpr)` and bootstrap CIs.
Behavior: tune LoRA rank and epochs until the reference attack has AUC ≥ 0.7 at ε=∞. Record the setting that achieves
it.
Proof: metrics recover a known AUC on synthetic Gaussians. `min_k_prob` matches log-probs computed by hand on a stub.
A GPU smoke test shows the reference AUC clearly above 0.5.

### Task 2: DP-SGD with per-sample gradients
Files: `src/lmaudit/dp.py`, `tests/test_dp.py`
Produces:
- `dp_sgd_step(model, params, batch, *, clip_norm, noise_multiplier, expected_batch_size, generator)`. It computes
  per-sample gradients via `torch.func` (`vmap(grad)`) over the LoRA params only and sums the clipped gradients over
  fixed-size physical micro-batches. It then adds N(0, σ²C²) and divides by the **expected** batch size qN, not the
  realised one. An empty Poisson batch yields pure noise.
- `poisson_batches(n, q, generator)`.
- `Accountant(kind="prv"|"rdp")` with `epsilon(delta)`.
Behavior: `finetune` accepts `epsilon` and calibrates σ to reach it.
Proof:
- The per-sample gradients match a single-example loop and Opacus `GradSampleModule` (atol 1e-5).
- Every clipped norm is ≤ C.
- With noise off and clip=∞, the result equals sum/qN.
- An empty batch gives noise only.
- The accountant's ε matches Opacus's own value.

### Task 3: canaries and the one-run audit (Steinke, Nasr, Jagielski 2023)
Files: `src/lmaudit/canaries.py`, `src/lmaudit/audit.py`, tests.
Produces:
- `make_canaries(m ≥ 1000, seed)`, where each canary is included by an **independent fair coin** and appears
  **exactly once**.
- `one_run_audit(scores, included, *, k_pos, k_neg, delta, confidence) -> float`, the ε lower bound. `k_pos` and
  `k_neg` (the abstention counts) are fixed before training.
- `clopper_pearson(...)` as a helper.
Proof:
- Inclusion is Bernoulli(½) per canary (a chi-square test with a fixed seed).
- On synthetic scores, a perfect attack's bound grows with m, and a random attack's bound is ≈ 0.
- Fixed inputs match values derived by hand from the paper's theorem.

### Task 4: black-box and white-box audits, and planted bugs
Files: `src/lmaudit/audit.py` (extend), `src/lmaudit/bugs.py`, tests.
Produces:
- The black-box audit: input canaries scored by the reference attack.
- The white-box audit: gradient canaries (Nasr et al. 2023, "Tight Auditing"), Dirac or random gradient vectors
  injected into the summed gradient and scored by their dot product with the model update.
- `Bug` variants for `dp_sgd_step`: `NO_CLIP`, `NOISE_SCALED_BY_REALISED_BATCH`, `FIXED_BATCH_ACCOUNTED_AS_POISSON`
  and `NOISE_TOO_SMALL(factor)`.
Behavior: for a correct run at a claimed ε, the empirical bound is ≤ ε. Each bug makes the white-box bound exceed
the claimed ε.
Proof: a CPU test on the tiny model asserts that the white-box audit flags `NO_CLIP` and `NOISE_TOO_SMALL(0.1)` and
passes the correct implementation. GPU runs fill in the figure.

### Task 5: LiRA and exposure (ε=∞ and one DP level only)
Files: `src/lmaudit/lira.py`, `src/lmaudit/memorization.py`, tests.
Produces:
- `train_lira_pool(K, cfg)`: K models, each trained on a random half of one pool, so each model serves as target
  and as shadow (Carlini et al. 2022). Online and offline LiRA come from the same pool.
- `exposure(model, canary, n_candidates)`, a **non-DP** experiment over repeat counts {1, 4, 16}, labelled as group
  privacy.
- `extract(model, canary)`.
Proof: LiRA's Gaussian fit on synthetic in/out losses recovers the planted shift. Exposure and extraction are tested
on stub log-prob functions (one that peaks at the secret, one that is uniform).
Report TPR@1% FPR. Report TPR@0.1% only with ≥10k non-members, and always with CIs.

### Task 6: report
Files: `src/lmaudit/cli.py` (`lmaudit run`, `lmaudit report`), `scripts/plots.py`, `README.md`, `THREAT_MODEL.md`
Figures:
1. Hero figure: empirical ε against accountant ε, y=x line, the black-box and white-box audits, and the bug runs.
2. Log-log ROC curves for ε ∈ {∞, 8, 1}.
3. Perplexity against ε.
4. Exposure against repeats (non-DP).
Docs:
- `THREAT_MODEL.md`: the adversary per audit, the privacy unit, the audit procedure as a checklist.
- README: a plain-language attack explainer, a "what this does not show" section, and a link to NIVA and
  VerifiedFedDP for the secure-aggregation and federated side.
Proof: `lmaudit run` on the tiny model with 2 ε values runs as a CI smoke test.

## Review focus
- Normalising by the expected batch size, and empty batches (Task 2).
- Each canary included by an independent coin; abstention counts fixed before training (Task 3).
- Gradient canaries injected before noise and after clipping (Task 4).
- No chunk of a document on both sides of the member split (Task 1).

Not doing: full-parameter DP, models beyond 160M, the multi-run Jagielski 2020 audit, zlib, three seeds for LiRA.
