from types import SimpleNamespace
from unittest.mock import Mock
import json
import random

import pytest
import torch

from cs336_alignment import drgrpo_grader, training_loop


def test_validation_scores_one_response_per_question():
    examples = [
        {"question": "question A", "answer": "working\n#### 2"},
        {"question": "question B", "answer": "working\n#### 4"},
        {"question": "question C", "answer": "working\n#### 8"},
    ]
    server = Mock()
    server.generate_completions.return_value = [
        SimpleNamespace(text="reason </think> <answer>2</answer>", token_ids=[1, 2], finish_reason="stop"),
        SimpleNamespace(text="reason </think> <answer>3</answer>", token_ids=[1, 2, 3], finish_reason="length"),
        SimpleNamespace(text="missing answer", token_ids=[1], finish_reason="stop"),
    ]
    sampling_params = {"temperature": 0.75, "max_tokens": 128, "n": 8, "seed": 17}
    original_params = sampling_params.copy()

    metrics = training_loop.perform_validation(
        server, examples, "User: {question}\nAssistant: <think>", sampling_params,
        drgrpo_grader.r1_zero_reward_fn, batch_size=2,
    )

    assert metrics == {
        "val/pass@1": pytest.approx(1 / 3),
        "val/mean_reward": pytest.approx(1 / 3),
        "val/mean_format_reward": pytest.approx(2 / 3),
        "val/num_examples": 3,
        "val/mean_response_length": 2.0,
        "val/truncation_rate": pytest.approx(1 / 3),
    }
    assert sampling_params == original_params
    server.generate_completions.assert_called_once_with(
        [f"User: question {letter}\nAssistant: <think>" for letter in "ABC"],
        {**original_params, "n": 1}, batch_size=2,
    )


def test_validation_rejects_missing_completions():
    server = Mock()
    server.generate_completions.return_value = []
    with pytest.raises(RuntimeError, match="one completion per question"):
        training_loop.perform_validation(
            server, [{"question": "A", "answer": "#### 2"}], "{question}",
            {"n": 8}, Mock(),
        )


def test_validation_rejects_empty_data():
    server = Mock()
    with pytest.raises(ValueError, match="at least one example"):
        training_loop.perform_validation(server, [], "{question}", {}, Mock())
    server.generate_completions.assert_not_called()


@pytest.mark.parametrize("requested_examples", [2, 99])
def test_training_validates_current_weights_at_interval_and_final_step(
    monkeypatch, tmp_path, requested_examples,
):
    monkeypatch.chdir(tmp_path)
    prompt_dir = tmp_path / "cs336_alignment" / "prompts"
    prompt_dir.mkdir(parents=True)
    (prompt_dir / "r1_zero.prompt").write_text("User: {question}\nAssistant: <think>")
    train_data = [{"question": f"train {i}", "answer": "#### 1"} for i in range(4)]
    val_data = [{"question": f"val {i}", "answer": "#### 1"} for i in range(5)]
    for name, examples in (("train", train_data), ("val", val_data)):
        (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(example) for example in examples)
        )

    model = torch.nn.Linear(1, 1)
    model.version = 0
    run = Mock()
    run.id = "fake-run"
    run.url = "https://example.invalid/fake-run"
    monkeypatch.setattr(training_loop.wandb, "init", Mock(return_value=run))
    monkeypatch.setattr(
        training_loop.checkpoint, "get_model_and_tokenizer",
        Mock(return_value=(model, None)),
    )

    # Mirror training's sampling with a private RNG: choosing the validation
    # subset must not consume the RNG used for training prompts.
    expected_rng = random.Random(123)
    expected_training_questions = [expected_rng.sample(train_data, 1)[0]["question"] for _ in range(3)]
    training_prompts = []
    validations = []

    class FakeServer:
        def start(self):
            pass

        def init_weight_sync(self, device):
            pass

        def sync_policy_weights(self, policy):
            self.version = policy.version

        def stop(self):
            pass

        def generate_completions(self, prompts, params, batch_size=None):
            if params["n"] == 1:
                validations.append((self.version, prompts.copy(), batch_size))
            else:
                training_prompts.extend(prompts)
            return [
                SimpleNamespace(
                    text="reason </think> <answer>1</answer>",
                    token_ids=[1, 2], finish_reason="stop",
                )
                for prompt in prompts for _ in range(params["n"])
            ]

    monkeypatch.setattr(training_loop.vllm_utils, "VLLMServer", lambda **kwargs: FakeServer())

    def fake_training_step(*args, **kwargs):
        model.version += 1
        return torch.tensor(0.0), {
            "rewards_metadata": {"mean_reward": 1.0, "mean_format_reward": 1.0},
            "grad_norm": 0.0, "train/token_entropy": 0.25,
        }

    train_step = Mock(side_effect=fake_training_step)
    monkeypatch.setattr(training_loop.train_util, "grpo_train_step", train_step)
    # The training loop and validation must use one answer per question only
    # during validation; training still generates two responses per prompt.
    hyperparameters = training_loop.TrainingHyperparameters(
        num_rollout_steps=3, steps_to_validation=2,
        train_batch_size=2, gradient_accumulation_steps=2,
        n_val_examples=requested_examples, validation_batch_size=2,
    )
    rng_state = random.getstate()
    try:
        random.seed(123)
        training_loop.run_training_loop(
            "fake-model", "r1_zero", str(tmp_path / "train.jsonl"),
            str(tmp_path / "val.jsonl"),
            training_loop.SamplingHyperparameters(rollout_batch_size=2, group_size=2),
            hyperparameters, policy_device="cpu",
            output_dir=tmp_path / "run",
        )
    finally:
        random.setstate(rng_state)

    assert train_step.call_count == 3
    assert [version for version, _, _ in validations] == [2, 3]
    assert validations[0][1] == validations[1][1]
    expected_count = min(requested_examples, len(val_data))
    assert all(len(prompts) == expected_count and batch_size == 2 for _, prompts, batch_size in validations)
    assert training_prompts == [
        f"User: {question}\nAssistant: <think>" for question in expected_training_questions
    ]
    assert all("User: val " in prompt for prompt in validations[0][1])
    validation_logs = [call for call in run.log.call_args_list if "val/pass@1" in call.args[0]]
    assert [call.kwargs["step"] for call in validation_logs] == [1, 2]
    assert all(call.args[0]["val/pass@1"] == 1.0 for call in validation_logs)
    assert all(call.args[0]["val/num_examples"] == expected_count for call in validation_logs)
    run.finish.assert_called_once()
    local_metrics = [json.loads(line) for line in (tmp_path / "run/metrics.jsonl").read_text().splitlines()]
    assert len(local_metrics) == 5
    assert [x["_step"] for x in local_metrics] == [0, 1, 1, 2, 2]
    assert all(x["train/token_entropy"] == 0.25 for x in local_metrics if "train/pass@1" in x)
    assert json.loads((tmp_path / "run/summary.json").read_text())["completed_updates"] == 3
    assert (tmp_path / "run/rollouts_step_000000.json").exists()
    assert (tmp_path / "run/rollouts_step_000002.json").exists()


def test_completion_lengths_fall_back_to_tokenization():
    tokenizer = Mock()
    tokenizer.encode.return_value = [10, 11, 12]
    metrics = training_loop.completion_statistics([
        SimpleNamespace(text="response", token_ids=[], finish_reason="stop"),
    ], tokenizer)
    assert metrics == {"mean_response_length": 3.0, "truncation_rate": 0.0}
    tokenizer.encode.assert_called_once_with("response", add_special_tokens=False)


def test_validation_uses_fixed_evaluation_seed_without_changing_rollout_seed():
    server = Mock()
    server.generate_completions.return_value = [
        SimpleNamespace(text="reason </think> <answer>2</answer>", token_ids=[4], finish_reason="stop"),
    ]
    params = {"n": 8, "seed": 3, "temperature": 1.0, "max_tokens": 512}
    training_loop.perform_validation(
        server, [{"question": "A", "answer": "#### 2"}], "{question}", params,
        drgrpo_grader.r1_zero_reward_fn, validation_seed=0,
    )
    assert server.generate_completions.call_args.args[1]["seed"] == 0
    assert params["seed"] == 3
