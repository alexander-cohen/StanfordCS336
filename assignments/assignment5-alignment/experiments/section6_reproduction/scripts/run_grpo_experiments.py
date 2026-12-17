#!/usr/bin/env python3
"""Plan or sequentially run the CS336 baseline and learning-rate experiments.

Each child process starts from the base model. Queue resumption skips completed
runs; it does not restore a partially trained model or optimizer.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
LEARNING_RATES = ("2e-6", "6e-6", "1e-5", "1.4e-5", "1.8e-5")
SEEDS = (0, 1, 2, 3)
MODEL = "allenai/OLMo-2-0425-1B"
SOURCE_PATHS = (
    "cs336_alignment/training_loop.py", "cs336_alignment/train_util.py",
    "cs336_alignment/vllm_utils.py", "cs336_alignment/checkpoint.py",
    "cs336_alignment/drgrpo_grader.py", "cs336_alignment/prompts/r1_zero.prompt",
    "cs336_alignment/prompts/question_only.prompt",
    "cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt",
    "scripts/run_grpo_experiments.py", "uv.lock",
    "scripts/run_assignment_pipeline.py", "scripts/check_on_policy_gpu.py",
)
DATA_PATHS = ("data/gsm8k/train.jsonl", "data/gsm8k/test.jsonl")


@dataclass(frozen=True)
class RunSpec:
    stage: str
    learning_rate: str
    seed: int
    prompt: str = "r1_zero"
    algorithm: str = "grpo"
    group_size: int = 8

    @property
    def run_id(self):
        if self.stage == "group":
            return f"group_g{self.group_size}_lr{self.learning_rate}_seed{self.seed}"
        if self.stage == "prompt":
            return f"prompt_{self.prompt}_lr{self.learning_rate}_seed{self.seed}"
        if self.stage == "algorithm":
            return f"{self.algorithm}_lr{self.learning_rate}_seed{self.seed}"
        if self.stage == "confirmation":
            return f"confirm_r1_zero_lr{self.learning_rate}_seed{self.seed}"
        return f"r1_zero_lr{self.learning_rate}_seed{self.seed}"


def build_plan(protocol=None):
    if protocol and protocol.get("run_plan") is not None:
        return [RunSpec(**item) for item in protocol["run_plan"]]
    # The baseline is the 1e-5 point in the sweep, rather than four extra jobs.
    return [RunSpec("baseline", "1e-5", seed) for seed in SEEDS] + [
        RunSpec("sweep", rate, seed)
        for rate in LEARNING_RATES if rate != "1e-5" for seed in SEEDS
    ]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_protocol(args):
    plan = read_json(args.plan_file) if args.plan_file else None
    if plan:
        if not isinstance(plan["updates"], int) or plan["updates"] < 1 or not plan["runs"]:
            raise ValueError("A custom plan requires a positive horizon and nonempty run list.")
        specs = [RunSpec(**item) for item in plan["runs"]]
        if len({spec.run_id for spec in specs}) != len(specs):
            raise ValueError("Custom plan contains duplicate run identities.")
        for spec in specs:
            rate = float(spec.learning_rate)
            if not 0 < rate < float("inf"):
                raise ValueError("Learning rates must be positive and finite.")
            if spec.algorithm not in ("grpo", "grpo_constant", "dr_grpo", "rft", "maxrl"):
                raise ValueError(f"Unknown algorithm: {spec.algorithm}")
            if spec.prompt not in ("r1_zero", "question_only", "r1_zero_three_shot_gsm8k"):
                raise ValueError(f"Unknown prompt: {spec.prompt}")
            if (not isinstance(spec.group_size, int) or isinstance(spec.group_size, bool)
                    or spec.group_size < 1 or args.rollout_batch_size % spec.group_size):
                raise ValueError("Each group size must be positive and divide the rollout batch size.")
    return {
        "version": 2, "model": MODEL, "prompt": "r1_zero",
        "updates": plan["updates"] if plan else args.updates, "seeds": list(SEEDS),
        "learning_rates": list(LEARNING_RATES),
        "rollout_batch_size": args.rollout_batch_size, "group_size": 8,
        "max_tokens": args.max_tokens, "temperature": 1.0,
        "microbatch_size": args.microbatch_size,
        "gradient_accumulation_steps": args.rollout_batch_size // args.microbatch_size,
        "token_entropy_scope": "nonzero_advantage_responses",
        "run_plan": plan["runs"] if plan else None,
        "prerequisites": plan.get("prerequisites", {}) if plan else {},
        "validation_examples": args.val_examples,
        "validation_interval": args.eval_every,
        "validation_batch_size": args.val_batch_size,
        "validation_seed": 0, "validation_subset_seed": 0,
        "runtime": {"NCCL_P2P_DISABLE": "1", "LD_LIBRARY_PATH": "unset"},
        "log_rollouts_every": args.log_every,
        "wandb_project": args.project,
        "source_sha256": {name: sha256(ROOT / name) for name in SOURCE_PATHS},
        "data_sha256": {name: sha256(ROOT / name) for name in DATA_PATHS},
    }


def verify_inputs(protocol):
    for kind in ("source_sha256", "data_sha256"):
        for name, expected in protocol[kind].items():
            if sha256(ROOT / name) != expected:
                raise RuntimeError(
                    f"{name} changed since this experiment was planned. "
                    "Use a new output directory for the changed procedure."
                )


def ensure_manifest(directory, protocol, group=None):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if path.exists():
        manifest = read_json(path)
        if manifest["protocol"] != protocol:
            raise RuntimeError("Existing manifest differs; use a new output directory.")
        if group is not None and manifest["wandb_group"] != group:
            raise RuntimeError("The W&B group differs from the saved manifest.")
        return manifest
    manifest = {
        "created_at": now(), "wandb_group": group or directory.name,
        "protocol": protocol,
        "runs": [{**asdict(spec), "run_id": spec.run_id} for spec in build_plan(protocol)],
    }
    write_json(path, manifest)
    return manifest


def busy_reason():
    """Protect the existing trainer and its shared, fixed vLLM port."""
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            argv = [x.decode(errors="replace") for x in
                    (path / "cmdline").read_bytes().split(b"\0") if x]
        except OSError:
            continue
        trainer = "cs336_alignment.training_loop" in argv or any(
            x.endswith("/training_loop.py") for x in argv
        )
        worker = "_worker" in argv and any(
            x.endswith("/run_grpo_experiments.py") for x in argv
        )
        if trainer or worker:
            return f"training process PID {path.name} is already running"
    try:
        with socket.create_connection(("127.0.0.1", 8000), timeout=1):
            return "vLLM port 8000 is already in use"
    except OSError:
        return None


@contextlib.contextmanager
def queue_lock():
    with (ROOT / ".grpo_experiment_queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another experiment queue already holds the Pod lock.") from error
        yield


def wait_until_idle(wait):
    previous = None
    while reason := busy_reason():
        if not wait:
            raise RuntimeError(reason + "; retry after it finishes, or use --wait.")
        if reason != previous:
            print(f"Waiting: {reason}. Your current run will be left running.", flush=True)
            previous = reason
        time.sleep(30)


def selected_plan(stage, shard_index=0, shard_count=1, protocol=None):
    plan = [spec for spec in build_plan(protocol) if stage == "all" or spec.stage == stage]
    return [spec for index, spec in enumerate(plan) if index % shard_count == shard_index]


def summarize(directory):
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"No experiment manifest at {manifest_path}")
    manifest = read_json(manifest_path)
    records = []
    plan = build_plan(manifest["protocol"])
    for spec in plan:
        run_dir = directory / spec.run_id
        status = read_json(run_dir / "status.json") if (run_dir / "status.json").exists() else {}
        record = {"run_id": spec.run_id, **asdict(spec), "status": status.get("state", "pending")}
        if record["status"] == "completed":
            record.update(read_json(run_dir / "summary.json"))
        records.append(record)
    columns = ["run_id", "stage", "learning_rate", "seed", "prompt", "algorithm", "group_size", "status", "completed_updates",
               "val/pass@1", "val/mean_reward", "val/mean_format_reward",
               "val/mean_response_length", "val/truncation_rate", "wandb_url"]
    with (directory / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader(); writer.writerows(records)
    aggregate = []
    groups = sorted({(s.learning_rate, s.prompt, s.algorithm, s.group_size) for s in plan})
    for rate, prompt, algorithm, group_size in groups:
        matches = lambda x: (x["learning_rate"], x["prompt"], x["algorithm"], x["group_size"]) == (rate, prompt, algorithm, group_size)
        complete = [x for x in records if matches(x) and x["status"] == "completed"]
        values = [x["val/pass@1"] for x in complete if isinstance(x.get("val/pass@1"), (int, float))]
        aggregate.append({
            "learning_rate": rate, "prompt": prompt, "algorithm": algorithm, "group_size": group_size,
            "completed_runs": len(complete), "expected_runs": sum(matches(asdict(s)) for s in plan),
            "final_val_accuracy_mean": statistics.mean(values) if values else None,
            "final_val_accuracy_std": statistics.stdev(values) if len(values) > 1 else None,
        })
    write_json(directory / "aggregate.json", aggregate)
    print(json.dumps(aggregate, indent=2), flush=True)
    return records


def run_worker(config_path):
    config = read_json(config_path)
    protocol = config["protocol"]
    verify_inputs(protocol)
    # Imported only in a worker: planning and queue summaries need no CUDA.
    import torch
    from cs336_alignment import checkpoint
    from cs336_alignment.training_loop import (
        SamplingHyperparameters, TrainingHyperparameters, run_training_loop,
    )
    if torch.cuda.device_count() < 2:
        raise RuntimeError("This training loop needs two visible GPUs in one Pod.")
    sampling = SamplingHyperparameters(
        rollout_batch_size=protocol["rollout_batch_size"], group_size=config.get("group_size", 8),
        sampling_temperature=protocol["temperature"], sampling_max_tokens=protocol["max_tokens"],
    )
    training = TrainingHyperparameters(
        num_rollout_steps=protocol["updates"], learning_rate=float(config["learning_rate"]),
        train_batch_size=protocol["rollout_batch_size"],
        gradient_accumulation_steps=protocol.get("gradient_accumulation_steps", protocol["rollout_batch_size"]),
        algorithm=config.get("algorithm", "grpo"),
        steps_to_validation=protocol["validation_interval"],
        n_val_examples=protocol["validation_examples"],
        validation_batch_size=protocol["validation_batch_size"],
        steps_to_log_training_rollouts=protocol["log_rollouts_every"],
    )
    # Catch termination normally so the existing atexit vLLM cleanup runs.
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    run_training_loop(
        checkpoint.OLMO, config.get("prompt", "r1_zero"), str(ROOT / DATA_PATHS[0]), str(ROOT / DATA_PATHS[1]),
        sampling, training, seed=config["seed"], validation_seed=protocol["validation_seed"],
        output_dir=config["run_dir"], experiment_config={
            "stage": config["stage"], "run_id": config["run_id"],
            "source_sha256": protocol["source_sha256"], "data_sha256": protocol["data_sha256"],
            "prerequisites": protocol.get("prerequisites", {}),
        },
        wandb_kwargs={
            "project": protocol["wandb_project"], "group": config["wandb_group"],
            "name": config["run_id"], "job_type": config["stage"],
            "tags": [config.get("prompt", "r1_zero"), config.get("algorithm", "grpo"),
                     config["stage"], f"group_size:{config.get('group_size', 8)}",
                     f"seed:{config['seed']}", f"updates:{protocol['updates']}"],
        },
    )


def execute(args):
    directory = args.output_dir.resolve()
    protocol = make_protocol(args)
    with queue_lock():
        manifest = ensure_manifest(directory, protocol, args.group)
        for spec in selected_plan(args.stage, args.shard_index, args.shard_count, protocol):
            verify_inputs(protocol)
            run_dir = directory / spec.run_id
            status_path = run_dir / "status.json"
            status = read_json(status_path) if status_path.exists() else {}
            if status.get("state") == "completed":
                summary = read_json(run_dir / "summary.json")
                if summary["completed_updates"] != protocol["updates"]:
                    raise RuntimeError(f"Inconsistent completed run: {spec.run_id}")
                print(f"Skipping completed {spec.run_id}", flush=True)
                continue
            wait_until_idle(args.wait)
            if run_dir.exists():
                if not args.retry_failed:
                    raise RuntimeError(
                        f"{spec.run_id} has an earlier incomplete attempt. --retry-failed "
                        "archives that attempt and restarts from the base model."
                    )
                archive = directory / "failed_attempts"
                archive.mkdir(exist_ok=True)
                run_dir.rename(archive / f"{spec.run_id}-{time.time_ns()}")
            run_dir.mkdir()
            config = {**asdict(spec), "run_id": spec.run_id, "run_dir": str(run_dir),
                      "wandb_group": manifest["wandb_group"], "protocol": protocol}
            write_json(run_dir / "config.json", config)
            state = {"state": "running", "started_at": now()}
            write_json(status_path, state)
            env = os.environ.copy()
            env.pop("LD_LIBRARY_PATH", None)
            env.update(NCCL_P2P_DISABLE="1", PYTHONHASHSEED=str(spec.seed),
                       WANDB_MODE="online", PYTHONUNBUFFERED="1")
            env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
            env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                       "_worker", str(run_dir / "config.json")]
            print(f"Starting {spec.run_id}; log: {run_dir / 'stdout.log'}", flush=True)
            with (run_dir / "stdout.log").open("w") as log:
                child = subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
                state["pid"] = child.pid
                write_json(status_path, state)
                try:
                    returncode = child.wait()
                except KeyboardInterrupt:
                    child.send_signal(signal.SIGINT)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.terminate()
                        try: child.wait(timeout=5)
                        except subprocess.TimeoutExpired: child.kill(); child.wait()
                    write_json(status_path, {**state, "state": "interrupted", "finished_at": now()})
                    raise
            summary_path = run_dir / "summary.json"
            success = returncode == 0 and summary_path.exists()
            if success:
                success = read_json(summary_path).get("completed_updates") == protocol["updates"]
            write_json(status_path, {**state, "state": "completed" if success else "failed",
                                     "returncode": returncode, "finished_at": now()})
            summarize(directory)
            if not success:
                raise RuntimeError(f"{spec.run_id} failed; see {run_dir / 'stdout.log'}")
        summarize(directory)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run"):
        p = sub.add_parser(command)
        p.add_argument("--stage", choices=("all", "baseline", "sweep", "prompt", "algorithm", "confirmation", "group"), default="all")
        p.add_argument("--plan-file", type=Path, help="JSON file defining the run matrix and update horizon.")
        p.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "grpo_200")
        p.add_argument("--updates", type=int, default=200)
        p.add_argument("--rollout-batch-size", type=int, default=256)
        p.add_argument("--microbatch-size", type=int, default=1,
                       help="Responses per forward pass. Accumulation count is derived from the full batch.")
        p.add_argument("--max-tokens", type=int, default=512)
        p.add_argument("--val-examples", type=int, default=1024)
        p.add_argument("--val-batch-size", type=int, default=32)
        p.add_argument("--eval-every", type=int, default=10)
        p.add_argument("--log-every", type=int, default=40)
        p.add_argument("--project", default="cs336-assignment5")
        p.add_argument("--group", default=None)
        p.add_argument("--shard-count", type=int, default=1,
                       help="Split the plan across this many independent two-GPU Pods.")
        p.add_argument("--shard-index", type=int, default=0,
                       help="Zero-based index for this Pod's portion of the plan.")
        if command == "run":
            p.add_argument("--wait", action="store_true", help="Wait for your existing training process to finish.")
            p.add_argument("--retry-failed", action="store_true", help="Archive incomplete attempts and restart them from the base model.")
    p = sub.add_parser("summarize")
    p.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / "grpo_200")
    p = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    if args.command in ("plan", "run"):
        if min(args.updates, args.rollout_batch_size, args.microbatch_size, args.max_tokens, args.val_examples,
               args.val_batch_size, args.eval_every, args.log_every) < 1:
            parser.error("Update, batch, validation, and logging settings must be positive.")
        if args.rollout_batch_size % 8:
            parser.error("Rollout batch size must be divisible by group size 8.")
        if args.rollout_batch_size % args.microbatch_size:
            parser.error("Microbatch size must divide rollout batch size.")
        if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
            parser.error("Require shard-count >= 1 and 0 <= shard-index < shard-count.")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == "_worker":
        run_worker(args.config)
    elif args.command == "summarize":
        summarize(args.output_dir.resolve())
    elif args.command == "plan":
        protocol = make_protocol(args)
        plan = selected_plan(args.stage, args.shard_index, args.shard_count, protocol)
        for spec in plan:
            print(f"{spec.stage:8s} {spec.run_id:55s} updates={protocol['updates']}")
        print(f"{len(plan)} unique runs; validation every {args.eval_every} updates on {args.val_examples} examples.")
    else:
        execute(args)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
