"""Compare direct-answer SFT with reasoning GRPO on GSM8K.

Run ``python -m cs336_alignment.answer_only_experiment --help`` for commands.
Training and generation share one device; no vLLM server is required.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from cs336_alignment import checkpoint, drgrpo_grader, train_util


ROOT = Path(__file__).resolve().parents[1]
DIRECT_PROMPT = (
    "Give only the final answer enclosed in <answer> </answer> tags. "
    "Do not include reasoning.\nUser: {question}\nAssistant:"
)


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    answer: str


@dataclass(frozen=True)
class TrainingExample:
    token_ids: list[int]
    prompt_length: int


@dataclass(frozen=True)
class Completion:
    text: str
    token_ids: list[int]
    truncated: bool


def load_data(path: Path) -> list[Example]:
    """Discard the supplied worked solutions immediately after parsing answers."""
    examples = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            question = row["question"].strip()
            _, separator, answer = row["answer"].rpartition("####")
            if not question or not separator or not answer.strip():
                raise ValueError(f"{path}:{line_number}: expected a question and a #### answer.")
            example_id = hashlib.sha256(question.encode()).hexdigest()
            if example_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate question.")
            seen.add(example_id)
            examples.append(Example(example_id, question, answer.strip()))
    if not examples:
        raise ValueError(f"{path}: dataset is empty.")
    return examples


def split_data(examples: list[Example], val_size: int, seed: int):
    if not 0 < val_size < len(examples):
        raise ValueError("--val-size must leave at least one training example.")
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    return shuffled[val_size:], shuffled[:val_size]


def prompt_template(method: str) -> str:
    if method == "sft":
        return DIRECT_PROMPT
    return (ROOT / "cs336_alignment/prompts/r1_zero.prompt").read_text()


def encode_prompt(tokenizer, prompt: str) -> list[int]:
    # Keep the tokenizer's usual prompt BOS, but never add a second BOS to answers.
    token_ids = tokenizer.encode(prompt, add_special_tokens=True)
    if not token_ids:
        raise ValueError("An empty prompt cannot predict an answer.")
    return token_ids


def training_example(prompt_ids, response_ids, max_length: int) -> TrainingExample:
    if not prompt_ids or not response_ids:
        raise ValueError("Training needs nonempty prompt and response tokens.")
    if len(prompt_ids) + len(response_ids) > max_length:
        raise ValueError("A training example exceeds --max-seq-length; increase it. No tokens were truncated.")
    return TrainingExample(list(prompt_ids) + list(response_ids), len(prompt_ids))


def encode_sft(example: Example, tokenizer, template: str, max_length: int):
    prompt_ids = encode_prompt(tokenizer, template.format(question=example.question))
    response_ids = tokenizer.encode(
        f" <answer>{example.answer}</answer>", add_special_tokens=False
    ) + [tokenizer.eos_token_id]
    return training_example(prompt_ids, response_ids, max_length)


def collate(examples: list[TrainingExample], pad_id: int, device):
    """Right pad training inputs; prompt and padding labels never enter the loss."""
    width = max(len(example.token_ids) for example in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    attention_mask = torch.zeros_like(ids)
    for i, example in enumerate(examples):
        length = len(example.token_ids)
        ids[i, :length] = torch.tensor(example.token_ids, device=device)
        labels[i, example.prompt_length:length] = ids[i, example.prompt_length:length]
        attention_mask[i, :length] = 1
    return ids, labels, attention_mask


def train_update(model, optimizer, examples, pad_id, microbatch_size, max_grad_norm,
                 advantages=None, policy_temperature=1.0):
    """Token-mean SFT or sequence-mean on-policy GRPO, with exact accumulation."""
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    target_tokens = sum(len(e.token_ids) - e.prompt_length for e in examples)
    total_loss = 0.0
    for start in range(0, len(examples), microbatch_size):
        batch = examples[start:start + microbatch_size]
        ids, labels, attention = collate(batch, pad_id, device)
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
        shifted_labels = labels[:, 1:]
        # GRPO differentiates the same temperature-scaled policy used to sample.
        policy_logits = logits[:, :-1].float()
        if advantages is not None:
            policy_logits = policy_logits / policy_temperature
        nll = F.cross_entropy(
            policy_logits.reshape(-1, logits.shape[-1]),
            shifted_labels.reshape(-1), ignore_index=-100, reduction="none",
        ).reshape_as(shifted_labels)
        if advantages is None:
            loss = nll.sum() / target_tokens
        else:
            # Reuse the assignment's on-policy objective and sequence normalization.
            per_token, _ = train_util.compute_policy_gradient_loss(
                advantages[start:start + len(batch)].to(device), -nll
            )
            loss = train_util.aggregate_loss_across_microbatch_sequence(
                per_token, shifted_labels.ne(-100)
            ) * (len(batch) / len(examples))
        loss.backward()
        total_loss += loss.detach().item()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"train/loss": total_loss, "train/grad_norm": grad_norm.item(),
            "train/target_tokens": target_tokens}


@torch.no_grad()
def generate(model, tokenizer, prompts: list[list[int]], max_new_tokens: int,
             temperature: float, max_length: int) -> list[Completion]:
    """Generate one completion per prompt, retaining the actual sampled token IDs."""
    device = next(model.parameters()).device
    width = max(map(len, prompts))
    if width + max_new_tokens > max_length:
        raise ValueError("Prompt plus generation budget exceeds --max-seq-length. No tokens were truncated.")
    # Decoder-only batched generation must be left padded, unlike training.
    ids = torch.full((len(prompts), width), tokenizer.pad_token_id,
                     dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    for i, prompt in enumerate(prompts):
        ids[i, -len(prompt):] = torch.tensor(prompt, device=device)
        attention[i, -len(prompt):] = 1
    config = GenerationConfig(
        do_sample=temperature > 0, max_new_tokens=max_new_tokens,
        num_beams=1, num_return_sequences=1, top_k=0, top_p=1.0,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        **({"temperature": temperature} if temperature > 0 else {}),
    )
    generated = model.generate(input_ids=ids, attention_mask=attention,
                               generation_config=config, use_cache=True)
    completions = []
    for tokens in generated[:, width:].tolist():
        ended = tokenizer.eos_token_id in tokens
        if ended:
            tokens = tokens[:tokens.index(tokenizer.eos_token_id) + 1]
        completions.append(Completion(
            tokenizer.decode(tokens, skip_special_tokens=True), tokens,
            not ended and len(tokens) >= max_new_tokens,
        ))
    return completions


def score_completion(text: str, answer: str):
    # Both arms use exactly the same extraction and semantic answer checker.
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    prediction = matches[-1].strip() if matches else drgrpo_grader.extract_answer(text)
    if prediction and "\\boxed" in prediction:
        prediction = drgrpo_grader.extract_answer(prediction)
    formatted = bool(prediction)
    correct = formatted and bool(drgrpo_grader.grade(prediction, answer))
    return prediction, {"answer_reward": float(correct), "reward": float(correct),
                        "format_reward": float(formatted)}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate(model, tokenizer, examples, template, args, output_path):
    device = next(model.parameters()).device
    was_training = model.training
    rows = []
    model.eval()
    synchronize(device)
    started = time.perf_counter()
    # Evaluations must not consume the training sampler's random stream.
    cuda_devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(args.eval_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(args.eval_seed)
            for start in range(0, len(examples), args.eval_batch_size):
                batch = examples[start:start + args.eval_batch_size]
                prompts = [encode_prompt(tokenizer, template.format(question=e.question)) for e in batch]
                completions = generate(model, tokenizer, prompts, args.max_new_tokens,
                                       args.eval_temperature, args.max_seq_length)
                for example, completion in zip(batch, completions, strict=True):
                    prediction, reward = score_completion(completion.text, example.answer)
                    rows.append({**asdict(example), "response": completion.text,
                                 "extracted_answer": prediction,
                                 "correct": bool(reward["answer_reward"]),
                                 "formatted": bool(reward["format_reward"]),
                                 "output_tokens": len(completion.token_ids),
                                 "truncated": completion.truncated})
    finally:
        model.train(was_training)
    synchronize(device)
    elapsed = time.perf_counter() - started
    with output_path.open("w", encoding="utf-8") as destination:
        for row in rows:
            destination.write(json.dumps(row) + "\n")
    return {"pass@1": np.mean([r["correct"] for r in rows]).item(),
            "format_rate": np.mean([r["formatted"] for r in rows]).item(),
            "truncation_rate": np.mean([r["truncated"] for r in rows]).item(),
            "mean_output_tokens": np.mean([r["output_tokens"] for r in rows]).item(),
            "num_examples": len(rows), "seconds": elapsed}


def load_model(model_id, device, args):
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(model_id), torch_dtype=dtype, device_map=str(device),
        attn_implementation=args.attention_implementation,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_id))
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an EOS token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    context = getattr(model.config, "max_position_embeddings", None)
    if context and args.max_seq_length > context:
        raise ValueError(f"--max-seq-length exceeds this model's context ({context}).")
    model.config.use_cache = False
    if args.method == "grpo":
        # Keep the sampling and update policies identical while allowing train()
        # during backward, which Transformers gradient checkpointing requires.
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
            for name in ("attention_dropout", "dropout"):
                if isinstance(getattr(module, name, None), float):
                    setattr(module, name, 0.0)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tokenizer


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def run(args):
    training, validation = split_data(load_data(args.train_data), args.val_size, args.split_seed)
    if args.method == "grpo" and args.batch_size // args.group_size > len(training):
        raise ValueError("Not enough training questions for one rollout batch.")
    template = prompt_template(args.method)
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use a CPU or CUDA device.")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())
    # Require a new directory so earlier checkpoints/results are never overwritten.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.pop("func", None)
    config.update(prompt_template=template, torch_version=torch.__version__,
                  transformers_version=transformers.__version__,
                  train_data_sha256=hashlib.sha256(args.train_data.read_bytes()).hexdigest())
    write_json(args.output_dir / "config.json", config)
    write_json(args.output_dir / "split.json", {
        "train_ids": [e.id for e in training], "validation_ids": [e.id for e in validation],
    })
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    started = time.perf_counter()
    model, tokenizer = load_model(args.model, device, args)
    config.update(model_commit=getattr(model.config, "_commit_hash", None),
                  dtype=str(next(model.parameters()).dtype), device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    write_json(args.output_dir / "config.json", config)
    run_logger = None
    if args.wandb_project:
        import wandb
        run_logger = wandb.init(project=args.wandb_project, name=args.output_dir.name, config=config)

    training_seconds = 0.0
    best_val, best_step = -1.0, None

    def log(metrics, step):
        metrics = {**metrics, "step": step, "train/seconds": training_seconds,
                   "compute/elapsed_seconds": time.perf_counter() - started}
        if device.type == "cuda":
            metrics["train/gpu_hours"] = training_seconds / 3600
            metrics["compute/gpu_hours"] = metrics["compute/elapsed_seconds"] / 3600
        print(json.dumps(metrics), flush=True)
        with (args.output_dir / "metrics.jsonl").open("a") as destination:
            destination.write(json.dumps(metrics) + "\n")
        if run_logger:
            run_logger.log(metrics, step=step)

    def validate(step):
        nonlocal best_val, best_step
        metrics = evaluate(model, tokenizer, validation, template, args,
                           args.output_dir / f"validation_step_{step:06d}.jsonl")
        log({f"val/{key}": value for key, value in metrics.items()}, step)
        # Select trained checkpoints on validation only. Keep step zero as a baseline.
        if step and metrics["pass@1"] > best_val:
            best_val, best_step = metrics["pass@1"], step
            model.save_pretrained(args.output_dir / "best_checkpoint")
            tokenizer.save_pretrained(args.output_dir / "best_checkpoint")

    try:
        validate(0)
        if args.method == "sft" and args.steps:
            encoded = [encode_sft(e, tokenizer, template, args.max_seq_length) for e in training]
        else:
            encoded = None
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                      betas=(0.9, 0.95), weight_decay=0.0)
        completed_steps = 0
        next_validation_seconds = args.eval_every_seconds
        for step in range(1, args.steps + 1):
            synchronize(device)
            step_started = time.perf_counter()
            rollout_metrics = {}
            if args.method == "sft":
                model.train()
                batch = rng.choices(encoded, k=args.batch_size)
                advantages = None
            else:
                # Disabling dropout keeps rollout and gradient policies identical.
                model.eval()
                questions = rng.sample(training, args.batch_size // args.group_size)
                repeated = [example for example in questions for _ in range(args.group_size)]
                prompts = [encode_prompt(tokenizer, template.format(question=e.question)) for e in repeated]
                completions = []
                for start in range(0, len(prompts), args.eval_batch_size):
                    completions.extend(generate(
                        model, tokenizer, prompts[start:start + args.eval_batch_size],
                        args.max_new_tokens, args.rollout_temperature, args.max_seq_length,
                    ))
                rewards = torch.tensor([
                    score_completion(c.text, e.answer)[1]["reward"]
                    for c, e in zip(completions, repeated, strict=True)
                ])
                advantages, _ = train_util.compute_group_normalized_rewards_grpo(rewards, args.group_size)
                batch = [training_example(p, c.token_ids, args.max_seq_length)
                         for p, c in zip(prompts, completions, strict=True)]
                rollout_metrics = {"train/pass@1": rewards.mean().item(),
                                   "train/rollout_tokens": sum(len(c.token_ids) for c in completions)}
                model.train()
            metrics = train_update(model, optimizer, batch, tokenizer.pad_token_id,
                                   args.microbatch_size, args.max_grad_norm, advantages,
                                   args.rollout_temperature)
            synchronize(device)
            training_seconds += time.perf_counter() - step_started
            completed_steps = step
            log({**metrics, **rollout_metrics}, step)
            exhausted = args.max_train_seconds is not None and training_seconds >= args.max_train_seconds
            evaluation_due = (
                training_seconds >= next_validation_seconds if next_validation_seconds is not None
                else step % args.eval_every == 0
            )
            if evaluation_due or step == args.steps or exhausted:
                validate(step)
                if next_validation_seconds is not None:
                    while next_validation_seconds <= training_seconds:
                        next_validation_seconds += args.eval_every_seconds
            if exhausted:
                break
        del optimizer, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        summary = {"method": args.method, "seed": args.seed, "completed_steps": completed_steps,
                   "training_seconds": training_seconds, "best_step": best_step,
                   "best_validation_pass@1": best_val if best_step is not None else None}
        if args.run_test:
            # The official test set is opened only after validation selection is finished.
            test = load_data(args.test_data)
            if {e.id for e in test} & {e.id for e in training + validation}:
                raise ValueError("Training/validation questions overlap the test set.")
            for name, source in [("base", args.model)] + (
                [("trained", args.output_dir / "best_checkpoint")] if best_step is not None else []
            ):
                model, tokenizer = load_model(source, device, args)
                metrics = evaluate(model, tokenizer, test, template, args,
                                   args.output_dir / f"test_{name}.jsonl")
                summary[f"test_{name}"] = metrics
                log({f"test_{name}/{k}": v for k, v in metrics.items()}, completed_steps + 1)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        summary["elapsed_seconds"] = time.perf_counter() - started
        if device.type == "cuda":
            summary["training_gpu_hours"] = training_seconds / 3600
            summary["total_gpu_hours"] = summary["elapsed_seconds"] / 3600
        write_json(args.output_dir / "summary.json", summary)
    finally:
        if run_logger:
            run_logger.finish()


def compare(args):
    def read_predictions(path):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        by_id = {r["id"]: r for r in rows}
        if not rows or len(by_id) != len(rows):
            raise ValueError("Prediction files must be nonempty with unique question IDs.")
        return by_id

    sft, grpo = read_predictions(args.sft), read_predictions(args.grpo)
    if sft.keys() != grpo.keys() or any(sft[i]["answer"] != grpo[i]["answer"] for i in sft):
        raise ValueError("Compare predictions for exactly the same questions and ground truths.")
    differences = np.array([int(sft[i]["correct"]) - int(grpo[i]["correct"]) for i in sorted(sft)])
    rng = np.random.default_rng(args.seed)
    # Chunk the paired bootstrap instead of allocating samples x test-size at once.
    bootstrapped = np.concatenate([
        rng.choice(differences, size=(min(100, args.bootstrap_samples - start), len(differences))).mean(axis=1)
        for start in range(0, args.bootstrap_samples, 100)
    ])
    low, high = np.quantile(bootstrapped, [0.025, 0.975]).tolist()
    result = {"num_questions": len(sft), "sft_pass@1": np.mean([r["correct"] for r in sft.values()]).item(),
              "grpo_pass@1": np.mean([r["correct"] for r in grpo.values()]).item(),
              "sft_minus_grpo": differences.mean().item(), "paired_bootstrap_95_ci": [low, high],
              "noninferiority_margin": args.margin, "rules_out_deficit_larger_than_margin": low > -args.margin,
              "scope": "Question uncertainty conditional on these checkpoints; repeat across training seeds."}
    print(json.dumps(result, indent=2))
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="Evaluate base, train SFT or GRPO, and select on validation.")
    train.set_defaults(func=run)
    train.add_argument("--method", choices=("sft", "grpo"), default="sft")
    train.add_argument("--model", default=checkpoint.OLMO)
    train.add_argument("--train-data", type=Path, default=ROOT / "data/gsm8k/train.jsonl")
    train.add_argument("--test-data", type=Path, default=ROOT / "data/gsm8k/test.jsonl")
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    train.add_argument("--steps", type=int, default=200, help="Optimizer updates; zero evaluates only the base model.")
    train.add_argument("--batch-size", type=int, default=32, help="SFT examples or GRPO responses per optimizer update.")
    train.add_argument("--microbatch-size", type=int, default=2)
    train.add_argument("--group-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-5)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--max-seq-length", type=int, default=2048)
    train.add_argument("--max-new-tokens", type=int, default=512)
    train.add_argument("--eval-every", type=int, default=20)
    train.add_argument("--eval-every-seconds", type=float,
                       help="Validate at training-time intervals instead of update intervals.")
    train.add_argument("--eval-batch-size", type=int, default=4)
    train.add_argument("--val-size", type=int, default=256)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--split-seed", type=int, default=0)
    train.add_argument("--eval-seed", type=int, default=0)
    train.add_argument("--eval-temperature", type=float, default=1.0)
    train.add_argument("--rollout-temperature", type=float, default=1.0)
    train.add_argument("--max-train-seconds", type=float, help="Training budget including rollouts, excluding validation; checked after each update.")
    train.add_argument("--attention-implementation", choices=("eager", "sdpa", "flash_attention_2"), default="sdpa")
    train.add_argument("--gradient-checkpointing", action="store_true")
    train.add_argument("--run-test", action="store_true", help="After selection, evaluate base and best trained checkpoint on the test set.")
    train.add_argument("--wandb-project", help="Optional W&B logging; local JSON logs are always saved.")
    comparison = subparsers.add_parser("compare", help="Paired comparison of final test predictions.")
    comparison.set_defaults(func=compare)
    comparison.add_argument("--sft", type=Path, required=True)
    comparison.add_argument("--grpo", type=Path, required=True)
    comparison.add_argument("--margin", type=float, default=0.02)
    comparison.add_argument("--bootstrap-samples", type=int, default=10000)
    comparison.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "train":
        if args.steps < 0 or min(args.batch_size, args.microbatch_size, args.max_seq_length,
                                 args.max_new_tokens, args.eval_every, args.eval_batch_size, args.val_size) < 1:
            parser.error("Steps must be nonnegative; sizes and evaluation interval must be positive.")
        if args.method == "grpo" and (args.group_size < 2 or args.batch_size % args.group_size):
            parser.error("GRPO needs group-size >= 2 and batch-size divisible by group-size.")
        if args.learning_rate <= 0 or args.max_grad_norm <= 0 or args.eval_temperature < 0 or args.rollout_temperature <= 0:
            parser.error("Learning rate, gradient norm and rollout temperature must be positive; eval temperature may be zero.")
        if args.max_train_seconds is not None and args.max_train_seconds <= 0:
            parser.error("--max-train-seconds must be positive.")
        if args.eval_every_seconds is not None and args.eval_every_seconds <= 0:
            parser.error("--eval-every-seconds must be positive.")
    elif args.bootstrap_samples < 1 or not 0 <= args.margin < 1:
        parser.error("Bootstrap samples must be positive; margin must be in [0, 1).")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
