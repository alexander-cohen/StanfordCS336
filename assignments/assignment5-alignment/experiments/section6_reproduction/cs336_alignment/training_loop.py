print("Started python")
import torch
import torch.nn.functional as F
import pprint
import numpy as np
from typing import Callable, Literal
from dataclasses import dataclass, asdict
import json
import wandb
import random
from pathlib import Path
print("Imported torch, numpy, pp, wandb, etc")
from transformers import PreTrainedTokenizer, PreTrainedModel
print("imported transformers")
from cs336_alignment import train_util, checkpoint, vllm_utils, drgrpo_grader
print("import train_util, checkpoint, vllm_utils")



""" 
Example hyperparameters

n_train_examples = 6400
n_val_examples = 1024
num_rollout_steps = 200
learning_rate = 1e-5
rollout_batch_size = train_batch_size = 256
group_size = 9
gradient_accumulation_steps = 32
sampling_temperature = 1.0 
sampling_max_tokens = 512
max_grad_norm = 1.0
optimizer = torch.optim.AdamW(
    policy.parameters(), lr = learning_rate, betas = (0.9, 0.95), weight_decay = 0.0)
steps_to_validation = 10
num_validation_samples = 1024
steps_to_log_training_rollouts = 40

Note that rollout_batch_size and train_batch_size count responses, not prompts. 
taking these = 256 means 32 prompts with 8 rollouts each

"""

@dataclass
class SamplingHyperparameters: 
    rollout_batch_size: int = 256 # rollout_batch_size = num_prompts * group_size 
    group_size: int = 8 # num responses per prompt
    num_prompts: int = None
    sampling_temperature: float = 1.0 # temperature for generation
    sampling_max_tokens: int = 512 # stop sampling here

    def __post_init__(self) -> None:
        assert(self.rollout_batch_size % self.group_size == 0)
        self.num_prompts = self.rollout_batch_size // self.group_size

@dataclass
class TrainingHyperparameters: 
    # for on-policy RL, each rollout step 
    # - samples prompts, 
    # - generates a rollout batch, 
    # - computes rewards and advantages, and 
    # - updates the policy
    num_rollout_steps: int = 200 

    train_batch_size: int = 256 # sample as rollout_batch_size for on-policy RL 
    # Number of microbatches per optimizer update. 256 means microbatch 1
    # for the 256-response A40 configuration; the handout's 32 means 8.
    gradient_accumulation_steps: int = 256
    algorithm: Literal["grpo", "grpo_constant", "dr_grpo", "rft", "maxrl"] = "grpo"

    ## AdamW parameters
    learning_rate: float = 3e-6 # learning rate for optimizer
    betas: tuple[float, float] = (0.9, 0.95) # betas for AdamW 
    weight_decay: float = 0.0 # weight decay for optimizer
    max_grad_norm: float | None = 1.0 # gradient clipping
    adamw_eps: float = 1e-8

    # perform validation after this many rollout steps 
    steps_to_validation: int = 10 
    n_val_examples: int = 1024 # number of samples to use for validation 
    validation_batch_size: int = 32 # number of validation prompts per vLLM request

    # log (some) training rollouts after this many steps
    steps_to_log_training_rollouts: int = 40


ALGORITHMS = {
    "grpo": ("mean", "std", "sequence"),
    "grpo_constant": ("mean", "std", "constant"),
    "dr_grpo": ("mean", "none", "constant"),
    "rft": ("none", "none", "constant"),
    "maxrl": ("mean", "mean", "constant"),
}


def algorithm_settings(name, batch_size, max_tokens):
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {name}")
    baseline, normalizer, loss = ALGORITHMS[name]
    return {
        "baseline": baseline,
        "advantage_normalizer": normalizer,
        "loss_normalization": loss,
        "normalization_constant": batch_size * max_tokens if loss == "constant" else None,
    }


def run_rl_rollout():
    """
    - Sync weights with vLLM server
    - Produce training rollouts
    - Take policy gradients 
    """
    pass

def extract_answer_gsm8k(answer):
    return answer.split("#### ")[-1]


def completion_statistics(completions, tokenizer=None):
    """Measure generated-token lengths, falling back to text tokenization."""
    lengths = []
    for completion in completions:
        tokens = getattr(completion, "token_ids", None)
        if tokens is None or (not tokens and completion.text):
            if tokenizer is None:
                raise ValueError("Response lengths need token_ids or a tokenizer.")
            tokens = tokenizer.encode(completion.text, add_special_tokens=False)
        lengths.append(len(tokens))
    count = len(completions)
    if count == 0:
        raise ValueError("Completion statistics require at least one response.")
    return {
        "mean_response_length": sum(lengths) / count,
        "truncation_rate": sum(
            getattr(c, "finish_reason", None) == "length" for c in completions
        ) / count,
    }


def json_value(value):
    """Convert numerical logging values without retaining computation graphs."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


def perform_validation(
        vllm_server,
        validation_data: list[dict[str, str]],
        system_prompt_text: str,
        sampling_params: dict,
        reward_fn: Callable[[str, str], dict[str, float]],
        batch_size: int = 32,
        tokenizer=None,
        validation_seed: int | None = None,
) -> dict[str, float | int]:
    """Score one sampled answer per question using already-synced vLLM weights.

    Retain the training temperature and token limit. An explicit validation
    seed can keep evaluation decoding fixed across training seeds. Generation
    runs on the inference server; validation does not call backward or an optimizer.
    """
    if not validation_data:
        raise ValueError("Validation data must contain at least one example.")
    if batch_size < 1:
        raise ValueError("Validation batch size must be positive.")

    prompts = [system_prompt_text.format(question=p["question"]) for p in validation_data]
    validation_sampling_params = {**sampling_params, "n": 1}
    if validation_seed is not None:
        validation_sampling_params["seed"] = validation_seed
    completions = vllm_server.generate_completions(
        prompts, validation_sampling_params, batch_size=batch_size
    )
    if len(completions) != len(validation_data):
        raise RuntimeError("Validation expected exactly one completion per question.")

    rewards = [
        reward_fn(completion.text, extract_answer_gsm8k(example["answer"]))
        for completion, example in zip(completions, validation_data)
    ]
    count = len(validation_data)
    return {
        "val/pass@1": sum(float(r["answer_reward"]) for r in rewards) / count,
        "val/mean_reward": sum(float(r["reward"]) for r in rewards) / count,
        "val/mean_format_reward": sum(float(r["format_reward"]) for r in rewards) / count,
        "val/num_examples": count,
        **{
            f"val/{key}": value
            for key, value in completion_statistics(completions, tokenizer).items()
        },
    }

def run_training_loop(
        model_id_or_dir, 
        system_prompt: Literal["question_only", "r1_zero", "r1_zero_three_shot_gsm8k"],
        training_set_file_path, 
        validation_set_file_path, 
        sampling_hyperparameters : SamplingHyperparameters, 
        training_hyperparameters : TrainingHyperparameters, 
        policy_device = "cuda:0", 
        *,
        seed: int | None = None,
        validation_seed: int = 0,
        wandb_kwargs: dict | None = None,
        output_dir: str | Path | None = None,
        experiment_config: dict | None = None,
): 
    """
    model_name: Model to load using checkpoint.get_model_and_tokenizer
    system_prompt: Selects a prompt to use for generation (one of 3 options)
    training_set_file_path: Path to a jsonl file, each line is a dict with question and answer
    validation_set_file_path: Use for validation
    sampling_hyperparameters: 

    Runs a GRPO training loop

    First, initialize 
    - vLLM server
    - wandb logging
    - datasets
    - model
    - optimizer

    Then, run training loop:
    - Sync weights with vLLM server
    - Produce training rollouts
    - Take policy gradients 
    
    While training, 
    - Periodically check performance on validation set 
    - Log generations
    """


    if min(
        training_hyperparameters.steps_to_validation,
        training_hyperparameters.n_val_examples,
        training_hyperparameters.validation_batch_size,
    ) < 1:
        raise ValueError("Validation interval, example count, and batch size must be positive.")
    batch_size = sampling_hyperparameters.rollout_batch_size
    accumulation_steps = training_hyperparameters.gradient_accumulation_steps
    if accumulation_steps < 1 or batch_size % accumulation_steps:
        raise ValueError("Accumulation steps must be positive and divide rollout batch size.")
    if training_hyperparameters.train_batch_size != batch_size:
        raise ValueError("These on-policy variants require train batch size equal to rollout batch size.")
    policy_settings = algorithm_settings(
        training_hyperparameters.algorithm, batch_size,
        sampling_hyperparameters.sampling_max_tokens,
    )

    # Each experiment starts independently. Validation uses the same questions
    # and decoding seed across all seeds and learning rates.
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    run_config = {
        "model_id": str(model_id_or_dir),
        "sampling": asdict(sampling_hyperparameters),
        "training": asdict(training_hyperparameters),
        "system_prompt": system_prompt,
        "seed": seed,
        "validation_seed": validation_seed,
        "experiment": experiment_config or {},
        "policy_gradient": policy_settings,
        "microbatch_size": batch_size // accumulation_steps,
        "token_entropy_scope": "nonzero_advantage_responses",
    }
    output_path = Path(output_dir) if output_dir is not None else None
    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)
        # This function cannot resume optimizer state. Never append a new
        # training run onto an earlier run's metric file.
        with (output_path / "metrics.jsonl").open("x"):
            pass
        (output_path / "run_config.json").write_text(json.dumps(run_config, indent=2))

    ## Retrieve system prompt text
    system_prompt_path = f"cs336_alignment/prompts/{system_prompt}.prompt"
    with open(system_prompt_path, "r") as f: 
        system_prompt_text = f.read()

    ## Initialize model
    model, tokenizer = checkpoint.get_model_and_tokenizer(model_id_or_dir, policy_device)
    print("Loaded model")

    ## Initialize vLLM server
    vllm_server = vllm_utils.VLLMServer(
        model_id=model_id_or_dir, load_format="dummy", seed=seed if seed is not None else 0
    )
    vllm_server.start()
    print("Started vLLM server")

    vllm_server.init_weight_sync(policy_device)

    # Initialize wandb logging
    wandb_options = {"project": "cs336-assignment5", **(wandb_kwargs or {})}
    wandb_run = wandb.init(config=run_config, **wandb_options)
    print("Initialized wandb login")

    def log_metrics(metrics, step):
        plain = json_value(metrics)
        wandb_run.log(plain, step=step)
        if output_path is not None:
            with (output_path / "metrics.jsonl").open("a") as file:
                file.write(json.dumps({"_step": step, **plain}) + "\n")

    ## Load training and validation datasets 
    ## Is a list of dicts, with entries "question" and "answer"
    with open(training_set_file_path, encoding="utf-8") as f:
        training_data = [json.loads(line) for line in f if line.strip()]

    with open(validation_set_file_path, encoding="utf-8") as f:
        validation_data = [json.loads(line) for line in f if line.strip()]
    if not validation_data:
        raise ValueError("Validation data must contain at least one example.")
    # Keep the same examples across evaluations without changing training's RNG.
    validation_data = random.Random(0).sample(
        validation_data, min(training_hyperparameters.n_val_examples, len(validation_data))
    )
    print("Loaded training and validation data")

    ## Initialize optimizer
    optimizer = torch.optim.AdamW(model.parameters(), 
                            lr = training_hyperparameters.learning_rate, 
                            betas = training_hyperparameters.betas, 
                            eps = 1e-8,
                            weight_decay = training_hyperparameters.weight_decay)
    print("Initialized optimizer")

    ## Initialize vLLM sampling params 
    sampling_params = {
        "temperature": sampling_hyperparameters.sampling_temperature,
        "max_tokens": sampling_hyperparameters.sampling_max_tokens,
        "n": sampling_hyperparameters.group_size, 
        "seed": seed if seed is not None else 0,
    }
    if system_prompt in ("r1_zero", "r1_zero_three_shot_gsm8k"):
        sampling_params.update(stop=["</answer>"], include_stop_str_in_output=True)
    print(f"Sampling params: {sampling_params}")

    ## Initialize reward function
    if system_prompt in ("r1_zero", "r1_zero_three_shot_gsm8k"):
        reward_fn = drgrpo_grader.r1_zero_reward_fn
    elif system_prompt == "question_only": 
        reward_fn = drgrpo_grader.question_only_reward_fn
    else: 
        raise ValueError(f"system_prompt = {system_prompt} not recognized")

    
    validation_metrics = {}
    for it in range(training_hyperparameters.num_rollout_steps):
        ### Perform a training iteration
        ## Send model weights to vLLM server
        vllm_server.sync_policy_weights(model)
        # print("Synced weights")

        ## Select prompts for batch
        training_data_batch = random.sample(training_data, sampling_hyperparameters.num_prompts)
        questions = [p["question"] for p in training_data_batch]
        prompts = [system_prompt_text.format(question=q) for q in questions]
        repeated_questions = [q for q in questions for _ in range(sampling_hyperparameters.group_size)]
        repeated_prompts = [p for p in prompts for _ in range(sampling_hyperparameters.group_size)]
        answers = [p["answer"] for p in training_data_batch]
        gt_answers = [extract_answer_gsm8k(a) for a in answers]
        repeated_gt_answers = [a for a in gt_answers for _ in range(sampling_hyperparameters.group_size)]
        # print(f"Prompts: {prompts}")
        # print(f"gt answers: {gt_answers}")


        ## Generate G rollouts per prompt
        ## vllm_response is a num_prompts * group_size list of VLLMCompletion objects (G responses to first prompt, followed by G for second, etc)
        ## Each completion object has entries 
        ## - finish_reason
        ## - text (of response)
        ## - token_ids (of response)
        vllm_response = vllm_server.generate_completions(
            prompts, 
            sampling_params, 
            batch_size = None)
        rollouts = [r.text for r in vllm_response]
        # print(f"Rollouts: {rollouts}")

        ## Perform training step ! 
        acc_loss, metadata = train_util.grpo_train_step(
            model, 
            tokenizer, 
            optimizer, 
            training_hyperparameters.gradient_accumulation_steps, 
            training_hyperparameters.max_grad_norm, 
            reward_fn, 
            repeated_prompts,
            rollouts,
            repeated_gt_answers, 
            sampling_hyperparameters.group_size,
            **policy_settings,
        )

        reward_metadata = metadata["rewards_metadata"]
        log_metrics({
            **metadata,
            "train/accumulated-loss": acc_loss,
            "train/pass@1": float(reward_metadata["mean_reward"]),
            "train/mean_reward": float(reward_metadata["mean_reward"]),
            "train/mean_format_reward": float(reward_metadata["mean_format_reward"]),
            "train/grad_norm": metadata["grad_norm"],
            **{
                f"train/{key}": value
                for key, value in completion_statistics(vllm_response, tokenizer).items()
            },
        }, step=it)

        ## Log rollouts 
        if (
            it % training_hyperparameters.steps_to_log_training_rollouts == 0
            or it + 1 == training_hyperparameters.num_rollout_steps
        ):
            rollout_rows = []
            for rollout_index, response in enumerate(rollouts):
                # vLLM returns consecutive groups of responses for each prompt.
                prompt_index = rollout_index // sampling_hyperparameters.group_size
                question = questions[prompt_index]
                ground_truth = gt_answers[prompt_index]
                correct = bool(reward_fn(response, ground_truth)["answer_reward"])

                if system_prompt == "question_only":
                    extracted_answer = drgrpo_grader.extract_answer(response)
                elif "<answer>" in response and "</answer>" in response:
                    extracted_answer = response.split("<answer>")[-1].replace("</answer>", "")
                    if "\\boxed" in extracted_answer:
                        extracted_answer = drgrpo_grader.extract_answer(extracted_answer)
                else:
                    extracted_answer = None
                if extracted_answer is not None:
                    extracted_answer = extracted_answer.strip()

                rollout_rows.append([it, question, ground_truth, response, extracted_answer, correct])

            rollout_table = wandb.Table(columns=[
                "step", "prompt", "ground_truth", "response", "extracted_answer", "correct"
            ])
            for row in sorted(rollout_rows, key=lambda row: not row[-1]):
                rollout_table.add_data(*row)

            wandb_run.log({"eval/rollouts": rollout_table}, step=it)
            if output_path is not None:
                (output_path / f"rollouts_step_{it:06d}.json").write_text(
                    json.dumps([
                        dict(zip(rollout_table.columns, row)) for row in rollout_rows
                    ], indent=2)
                )

        completed_updates = it + 1
        if (
            completed_updates % training_hyperparameters.steps_to_validation == 0
            or completed_updates == training_hyperparameters.num_rollout_steps
        ):
            print(f"Running validation after {completed_updates}/{training_hyperparameters.num_rollout_steps} updates", flush=True)
            vllm_server.sync_policy_weights(model)
            validation_metrics = perform_validation(
                vllm_server,
                validation_data,
                system_prompt_text,
                sampling_params,
                reward_fn,
                batch_size=training_hyperparameters.validation_batch_size,
                tokenizer=tokenizer,
                validation_seed=validation_seed,
            )
            log_metrics(validation_metrics, step=it)
            print(
                f"Validation: pass@1={validation_metrics['val/pass@1']:.4f}, "
                f"mean_reward={validation_metrics['val/mean_reward']:.4f}, "
                f"format={validation_metrics['val/mean_format_reward']:.4f}, "
                f"response_tokens={validation_metrics['val/mean_response_length']:.1f}, "
                f"n={validation_metrics['val/num_examples']}",
                flush=True,
            )

    wandb_run.finish()
    vllm_server.stop()
    summary = {
        "completed_updates": training_hyperparameters.num_rollout_steps,
        "wandb_run_id": getattr(wandb_run, "id", None),
        "wandb_url": getattr(wandb_run, "url", None),
        **validation_metrics,
    }
    if output_path is not None:
        (output_path / "summary.json").write_text(json.dumps(json_value(summary), indent=2))
    return summary
        



def vllm_test():
    print("Running vllm test")
    print("Starting vllm server")
    vllm_server = vllm_utils.VLLMServer(gpu = 0, model_id = checkpoint.OLMO)
    print("Created vllm server")
    vllm_server.start()
    print("Started vllm")

    sampling_params = {
        "temperature": 1.0, 
        "max_tokens": 100, 
        "n": 5, 
        "seed": 0,
    }


    
    res = vllm_server.generate_completions(["the capital of nevada is ", "Once upon a time a girl was playing basketball, and"], sampling_params)
    print("Computed generations")

    print("Results:")
    for c in res:
        print(c.text)
        print("\n\n--------------\n\n")

    vllm_server.stop()

if __name__ == "__main__":
    # vllm_test()

    print("Testing run_training_loop script")
    sampling_hyperparams = SamplingHyperparameters()
    training_hyperparams = TrainingHyperparameters(steps_to_log_training_rollouts=15, num_rollout_steps=1000)
    run_training_loop(checkpoint.OLMO, 
                      "r1_zero", 
                      "data/gsm8k/train.jsonl",
                      "data/gsm8k/test.jsonl",
                      sampling_hyperparams, 
                      training_hyperparams)


## srun command: 
# srun --account=torch_pr_1323_general --nodes=1 --ntasks=1      --gres=gpu:1 --mem=16G --time=00:15:00      uv run --env-file .env --extra gpu      python -u -m cs336_alignment.training_loop
