from types import SimpleNamespace
from unittest.mock import Mock
import json
import random

import pytest
import torch

from cs336_alignment import drgrpo_grader, training_loop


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

