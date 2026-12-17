# Off-policy experiments

All live training code is in the assignment's `cs336_alignment/` package. Experiment directories hold configurations, results and checkpoints.

- `cs336_alignment/section6_training.py`: sampling, frozen old-policy scoring, minibatch updates, validation and logging.
- `cs336_alignment/offpolicy.py`: naive, unclipped token ratios, GRPO clipping and GSPO sequence ratios.
- `cs336_alignment/train_util.py`: the shared optimizer step.
- `scripts/section6_pipeline.py`: four seeds for each of four off-policy methods and four matched on-policy controls.

## Batch-size convention

The normal training code's historical field `TrainingHyperparameters.gradient_accumulation_steps` means the number of responses in a microbatch. That meaning is preserved. A value of 1 still processes one response per forward/backward pass.

The off-policy helper's `accumulation_steps` parameter counts accumulation passes. It converts that count into a response-microbatch size before calling the shared optimizer. The Section 6 launcher sets the normal training field to 4: optimizer batches of 8 responses use two passes, and matched 256-response controls use 64 passes, before zero-advantage pruning. Run configurations record both quantities and the legacy field's meaning.

Each inference batch contains 256 responses: 32 questions with eight answers each. Ratio-based methods score all responses before the first optimizer update, freeze those old scores, and process each eight-response group once. After 32 optimizer updates, fresh answers are sampled. The matched on-policy control takes one update per fresh batch.

The historical matrix uses OLMo-2-0425-1B, r1_zero prompts, LR 1e-5, 200 inference batches, temperature 1 and a maximum of 512 generated response tokens. Token clipping uses width 0.2; GSPO uses 0.0003. These reproduce the earlier schedules: 6,400 off-policy optimizer updates or 200 on-policy updates.

## Commands

From `assignments/assignment5-alignment`, inspect options without launching training:

```sh
uv run --extra gpu python scripts/section6_pipeline.py --help
```

On a machine with two allocated GPUs, local GSM8K data under `data/gsm8k/`, and W&B configured, each shard runs sequentially:

```sh
env -u LD_LIBRARY_PATH uv run --extra gpu python scripts/section6_pipeline.py --shard-index 0
```

Use shard 1 on the other machine for the complementary ten runs. The launcher runs CPU checks and a GPU preflight, records source and data hashes, and refuses to overwrite incompatible or incomplete results. It starts from the current code; it has no dependency on the old Runpod queue directories. Invoking the launcher explicitly starts GPU experiments.

CPU regressions:

```sh
uv run pytest tests/test_grpo.py tests/test_on_policy_variants.py tests/test_offpolicy_invariants.py tests/test_offpolicy_loop.py tests/test_section6_pipeline.py tests/test_offpolicy_validation.py tests/test_experiment_metrics.py -q
```

## Historical evidence

The former duplicate folder is preserved in Git commit `650df20cc031399dc2519e704fad8d94e04d91ca`. Exact historical source archives, including archive SHA-256 manifests, remain under the local `experiments/sections3_6_report/` folder. Reports, rollout text, checkpoints and NYU run files remain at their existing paths. The separate NYU FP32 precision run remains distinct from the historical BF16 Section 6 protocol. This integration does not start, restart or alter any remote experiment.
