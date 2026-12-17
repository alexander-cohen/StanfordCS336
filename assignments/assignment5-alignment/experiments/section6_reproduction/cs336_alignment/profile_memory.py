r"""Find CUDA training microbatch limits for checkpoint.OLMO.

Run on the training GPU, from the assignment directory::

    uv run --extra gpu python -m cs336_alignment.profile_memory \
        --seq-lengths 128 256 512 1024 2048 4096 \
        --max-batch-size 256 --output profiles/olmo_memory.json

Lengths count tokens passed into the model (prompt plus response, after shifting).
Each trial uses synthetic tokens, the existing get_response_log_probs helper,
backward, gradient clipping, and AdamW. Two microbatches per update include the
memory cost of accumulating into existing gradients. AdamW uses zero learning
rate and weight decay; no checkpoint is written. The model loader, BF16 weights,
attention implementation, and use_cache configuration match checkpoint.py.

The report includes the largest fitting microbatch and the largest one leaving
--headroom of total VRAM free (10% by default). A result at --max-batch-size is
only a lower bound. Other GPU workloads must remain stable during the search.
This profiles policy training only: vLLM, weight sync, rollout-wide tensors, and
entropy computation are excluded. It is a capacity estimate for this synthetic
workload, not a guarantee that the complete RL loop fits.

Memory APIs: https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management
"""

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Callable


GIB = 1024**3


def find_max_batch(fits: Callable[[int], bool], limit: int) -> int:
    """Exponential search, then integer bisection; assume monotonic fit results."""
    if limit < 1:
        return 0
    lower, upper = 0, 1
    while fits(upper):
        lower = upper
        if upper == limit:
            return upper
        upper = min(upper * 2, limit)
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if fits(middle):
            lower = middle
        else:
            upper = middle
    return lower


def profile_step(model, optimizer, input_ids, labels, accumulation_steps: int) -> None:
    """Exercise the existing log-probability path, without implementing RL."""
    import torch
    from cs336_alignment.train_util import get_response_log_probs

    for _ in range(accumulation_steps):
        log_probs = get_response_log_probs(model, input_ids, labels)["log_probs"]
        loss = -log_probs.mean() / accumulation_steps
        loss.backward()
        del loss, log_probs
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def probe(model, optimizer, device, batch_size: int, seq_length: int, args) -> dict:
    import torch

    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    free_before, total = torch.cuda.mem_get_info(device)
    # Add this process's existing reservation back to global free memory.
    available = free_before + torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    result = {"batch_size": batch_size, "seq_length": seq_length}
    started = time.perf_counter()
    tokens = None
    try:
        tokens = torch.randint(
            model.config.vocab_size, (batch_size, seq_length + 1), device=device
        )
        for _ in range(args.steps):
            profile_step(
                model, optimizer, tokens[:, :-1], tokens[:, 1:],
                args.accumulation_steps,
            )
        torch.cuda.synchronize(device)
        result["status"] = "ok"
    except torch.cuda.OutOfMemoryError as exc:
        # Do not retain the traceback: it holds failed forward/backward tensors.
        result.update(status="oom", error=str(exc))
    finally:
        optimizer.zero_grad(set_to_none=True)
        tokens = None

    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    estimated_free = available - peak_reserved
    result.update(
        peak_allocated_gib=peak_allocated / GIB,
        peak_reserved_gib=peak_reserved / GIB,
        estimated_free_at_peak_gib=estimated_free / GIB,
        within_headroom=(
            result["status"] == "ok" and estimated_free >= args.headroom * total
        ),
        elapsed_seconds=time.perf_counter() - started,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--seq-lengths", nargs="+", type=int, default=[128, 256, 512, 1024, 2048, 4096]
    )
    parser.add_argument(
        "--max-batch-size", type=int, default=256,
        help="Search cap, in sequences per microbatch.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--steps", type=int, default=3,
        help="Full AdamW updates per trial; at least two.",
    )
    parser.add_argument(
        "--accumulation-steps", type=int, default=2, help="Microbatches per update."
    )
    parser.add_argument(
        "--headroom", type=float, default=0.1,
        help="Fraction of total VRAM to leave free.",
    )
    parser.add_argument("--output", type=Path, default=Path("profiles/olmo_memory.json"))
    args = parser.parse_args(argv)
    if min(args.seq_lengths) < 1 or args.max_batch_size < 1 or args.accumulation_steps < 1:
        parser.error("Sequence lengths, batch limit, and accumulation steps must be positive.")
    if args.steps < 2:
        parser.error("Use at least two steps to include steady-state optimizer memory.")
    if not 0 <= args.headroom < 1:
        parser.error("--headroom must be in [0, 1).")
    return args


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def main(argv=None) -> None:
    args = parse_args(argv)
    import torch
    import transformers
    from cs336_alignment import checkpoint

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("This probe requires an NVIDIA CUDA GPU. Run it inside your GPU allocation.")
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    print(f"Loading {checkpoint.OLMO} on {device}", flush=True)
    model, _ = checkpoint.get_model_and_tokenizer(checkpoint.OLMO, str(device))
    model.train()
    context_limit = getattr(model.config, "max_position_embeddings", None)
    if context_limit is not None and max(args.seq_lengths) > context_limit:
        raise SystemExit(
            f"Requested sequence length exceeds the model context limit ({context_limit})."
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0, betas=(0.9, 0.95), weight_decay=0.0
    )

    # Allocate AdamW's lazy state before any capacity search, so OOM cannot
    # leave partially initialized optimizer state between candidate trials.
    warmup = probe(model, optimizer, device, 1, min(8, min(args.seq_lengths)), args)
    if warmup["status"] != "ok":
        raise SystemExit(
            "Model, gradients, and AdamW state do not fit even at the tiny warmup shape.\n"
            + warmup["error"]
        )

    report = {
        "model": checkpoint.OLMO,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "total_memory_gib": torch.cuda.get_device_properties(device).total_memory / GIB,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "dtype": str(next(model.parameters()).dtype),
        "attention_implementation": model.config._attn_implementation,
        "use_cache": model.config.use_cache,
        "steps_per_trial": args.steps,
        "accumulation_steps": args.accumulation_steps,
        "headroom_fraction": args.headroom,
        "max_batch_size": args.max_batch_size,
        "scope": "Synthetic policy training; excludes vLLM, weight sync, and rollout-wide storage.",
        "warmup": warmup,
        "trials": [],
        "summary": [],
        "complete": False,
    }
    save_report(report, args.output)

    for length in sorted(set(args.seq_lengths)):
        trials = {}

        def trial(batch_size):
            if batch_size not in trials:
                print(f"seq={length:5d} microbatch={batch_size:4d}: probing...", flush=True)
                result = probe(model, optimizer, device, batch_size, length, args)
                trials[batch_size] = result
                report["trials"].append(result)
                save_report(report, args.output)
                print(
                    f"  {result['status']}: allocated={result['peak_allocated_gib']:.2f} GiB, "
                    f"reserved={result['peak_reserved_gib']:.2f} GiB, "
                    f"headroom={'yes' if result['within_headroom'] else 'no'}",
                    flush=True,
                )
            return trials[batch_size]

        largest = find_max_batch(
            lambda batch: trial(batch)["status"] == "ok", args.max_batch_size
        )
        recommended = find_max_batch(
            lambda batch: trial(batch)["within_headroom"], largest
        )
        report["summary"].append({
            "seq_length": length,
            "largest_fitting_microbatch": largest,
            "fit_search_hit_cap": largest == args.max_batch_size,
            "microbatch_with_headroom": recommended,
            "headroom_search_hit_cap": recommended == args.max_batch_size,
            "recommended_peak_allocated_gib": (
                trials[recommended]["peak_allocated_gib"] if recommended else None
            ),
        })
        save_report(report, args.output)

    report["complete"] = True
    save_report(report, args.output)
    print(f"\n{'Sequence':>8}  {'Max fitting':>12}  {'With headroom':>14}")
    for row in report["summary"]:
        cap = "+" if row["fit_search_hit_cap"] else ""
        safe_cap = "+" if row["headroom_search_hit_cap"] else ""
        print(
            f"{row['seq_length']:8d}  "
            f"{str(row['largest_fitting_microbatch']) + cap:>12}  "
            f"{str(row['microbatch_with_headroom']) + safe_cap:>14}"
        )
    print(f"\n+ means the search reached --max-batch-size. Results: {args.output}")


if __name__ == "__main__":
    main()
