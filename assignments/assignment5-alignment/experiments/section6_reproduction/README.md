# Section 6 off-policy experiment source

This is the exact source snapshot used for the completed Section 6 experiments in the local `sections3_6_report` report. It contains the assignment scaffolding, Alex's existing implementation, and experiment extensions added by Codex. `SOURCE_MANIFEST.json` records the original archive and SHA-256 hashes of all 47 archived files. The Python source is unchanged from that archive.

The later NYU run with FP32 optimizer parameters is a separate experiment in the assignment's local `experiments/nyu_grpo_followup/` folder. This historical snapshot loads BF16 model parameters and computes log-softmax in FP32.

## Where the off-policy code lives

- `scripts/section6_pipeline.py`: the 20-run experiment matrix, four seeds per method, job configuration, checks and original two-Pod queue.
- `cs336_alignment/section6_training.py`: `run_offpolicy_training` generates batches and synchronizes weights; `train_rollout_batch` freezes the old scores and performs the optimizer updates.
- `cs336_alignment/offpolicy.py`: frozen sampling-policy log probabilities and the naive, unclipped, GRPO-clipped and GSPO losses.
- `cs336_alignment/train_util.py`: reward/advantage computation, response masking, microbatch gradient accumulation and Adam steps.
- `cs336_alignment/vllm_utils.py`: answer generation and training-to-vLLM weight synchronization.

This uses PyTorch and Transformers for training, vLLM for generation, and W&B plus local JSON files for logging. The off-policy implementation is custom code, rather than a TRL trainer.

## Historical protocol

Model: `allenai/OLMo-2-0425-1B`. Prompt: `r1_zero`. Learning rate: `1e-5`. Seeds: 0, 1, 2, 3. Maximum generated response length: 512 tokens. Temperature: 1.

Each inference batch contains 256 responses: 32 questions with eight answers each. Before any weight update, the ratio-based methods save the sampling model's response-token log probabilities for the entire batch. Those old scores stay frozen while the current scores are recomputed during training.

| Schedule | Responses per optimizer update | Microbatch size | Accumulation passes per update | Updates before fresh generation |
| --- | ---: | ---: | ---: | ---: |
| Off-policy | 8 | 4 | 2 | 32 |
| Matched on-policy control | 256 | 4 | 64 | 1 |

The off-policy schedule processes each eight-response group once, then samples fresh answers after all 32 groups. It does not perform 32 epochs over every response. Zero-advantage pruning can reduce the actual forward-pass count while preserving the original full-batch loss denominator.

The four off-policy variants are naive (`method="none"`), token ratios without clipping (`noclip`), token clipping (`grpo`, width 0.2), and response-length-normalized sequence clipping (`gspo`, width 0.0003). Each has four seeds. Four matched on-policy controls bring the matrix to 20 runs. Each run uses 200 inference batches: 6,400 optimizer updates for off-policy and 200 for the control.

## Inspect and test

Run commands from this directory so imports select this snapshot:

```sh
uv sync --frozen
uv run --frozen pytest tests/test_grpo.py tests/test_on_policy_variants.py tests/test_offpolicy_invariants.py tests/test_offpolicy_loop.py tests/test_section6_pipeline.py tests/test_validation.py tests/test_experiment_metrics.py -q
```

The relative `tests/fixtures` and `tests/_snapshots` links reuse the assignment's existing tracked test assets. They avoid copying model fixtures and golden outputs into this folder. No GPU experiment runs during these CPU checks.

For GPU dependencies, use `uv sync --frozen --extra gpu` on Linux. Training needs local GSM8K files at `data/gsm8k/train.jsonl` and `data/gsm8k/test.jsonl`, plus a model cache and two GPUs. Generated data, credentials, model weights and experiment results are not part of this source snapshot.

The original `section6_pipeline.py` queue is preserved byte for byte, including its gates for earlier Runpod queues under `/workspace/cs336-next`. It is not a generic fresh-cluster launcher. The training entry point is `run_offpolicy_training`; its call and exact settings are in `worker` in the pipeline script. Checking out this directory does not launch or resume any experiment.

Validation before this snapshot was committed: all 66 tests in the CPU command above passed.
