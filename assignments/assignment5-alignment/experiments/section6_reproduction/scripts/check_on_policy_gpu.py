#!/usr/bin/env python3
"""Deferred A40 integration/memory check; all test weights are discarded."""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from cs336_alignment import checkpoint, drgrpo_grader, train_util, vllm_utils
from cs336_alignment.training_loop import ALGORITHMS, algorithm_settings, extract_answer_gsm8k
import run_grpo_experiments as queue


def check(output, microbatch_size=1):
    if microbatch_size not in (1, 2, 4, 8):
        raise ValueError("The preflight microbatch must be 1, 2, 4, or 8 responses.")
    if torch.cuda.device_count() < 2:
        raise RuntimeError("The integration check needs two GPUs.")
    model, tokenizer = checkpoint.get_model_and_tokenizer(checkpoint.OLMO, "cuda:0")
    server = vllm_utils.VLLMServer(model_id=checkpoint.OLMO, load_format="dummy", seed=17)
    report = {"passed": False, "gpu_names": [torch.cuda.get_device_name(i) for i in range(2)],
              "source_sha256": {name: queue.sha256(queue.ROOT / name) for name in queue.SOURCE_PATHS},
              "algorithms": {}, "prompts": {}, "microbatch_size": microbatch_size}
    try:
        server.start()
        server.init_weight_sync("cuda:0")
        server.sync_policy_weights(model)
        for prompt_name in ("r1_zero", "question_only", "r1_zero_three_shot_gsm8k"):
            prompt = (queue.ROOT / f"cs336_alignment/prompts/{prompt_name}.prompt").read_text()
            params = {"n": 2, "max_tokens": 32, "temperature": 1.0, "seed": 17}
            if prompt_name != "question_only":
                params.update(stop=["</answer>"], include_stop_str_in_output=True)
            responses = server.generate_completions([prompt.format(question="What is 1 + 1?")], params)
            if len(responses) != 2:
                raise RuntimeError(f"Incorrect generation count for {prompt_name}")
            report["prompts"][prompt_name] = {"responses": len(responses), "sampling": params}

        # Use the longest training prompt and a nearly 512-token response to
        # exercise the worst prompt-ablation shape at the requested microbatch.
        examples = [json.loads(line) for line in (queue.ROOT / queue.DATA_PATHS[0]).read_text().splitlines() if line]
        longest = max(examples, key=lambda row: len(tokenizer.encode(row["question"])))
        template = (queue.ROOT / "cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt").read_text()
        prompt = template.format(question=longest["question"])
        truth = extract_answer_gsm8k(longest["answer"])
        filler = tokenizer.decode(tokenizer.encode("Check the arithmetic carefully. " * 200)[:470])
        correct = filler + " </think> <answer>" + truth + "</answer>"
        incorrect = filler + " </think> <answer>intentionally incorrect</answer>"
        if not drgrpo_grader.r1_zero_reward_fn(correct, truth)["reward"]:
            raise RuntimeError("Synthetic correct answer was rejected by the grader.")
        if drgrpo_grader.r1_zero_reward_fn(incorrect, truth)["reward"]:
            raise RuntimeError("Synthetic incorrect answer was accepted by the grader.")
        responses = [correct, incorrect] * 4
        report["stress_prompt_tokens"] = len(tokenizer.encode(prompt))
        report["stress_response_tokens"] = max(len(tokenizer.encode(response)) for response in responses)
        for algorithm in ALGORITHMS:
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-8, betas=(0.9, 0.95), weight_decay=0)
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            loss, metrics = train_util.grpo_train_step(
                model, tokenizer, optimizer, 8 // microbatch_size, 1.0, drgrpo_grader.r1_zero_reward_fn,
                [prompt] * 8, responses, [truth] * 8, 8,
                **algorithm_settings(algorithm, 8, 512),
            )
            torch.cuda.synchronize()
            norm = float(metrics["grad_norm"])
            if not torch.isfinite(loss) or not (0 < norm < float("inf")):
                raise RuntimeError(f"No finite nonzero training gradient for {algorithm}")
            server.sync_policy_weights(model)
            report["algorithms"][algorithm] = {
                "loss": float(loss), "grad_norm": norm,
                "forward_microbatches": metrics["train/forward_microbatches"],
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "seconds": time.monotonic() - start,
            }
            del optimizer
            gc.collect()
            torch.cuda.empty_cache()
        report["passed"] = True
    finally:
        server.stop()
        output.parent.mkdir(parents=True, exist_ok=True)
        queue.write_json(output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--microbatch-size", type=int, default=1)
    args = parser.parse_args()
    check(args.output, args.microbatch_size)
