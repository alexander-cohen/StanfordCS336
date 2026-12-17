import copy
import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from cs336_alignment import answer_only_experiment as experiment


def test_split_is_fixed_and_worked_solutions_are_discarded(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text("\n".join(json.dumps({
        "question": f"Question {i}", "answer": f"SECRET WORKING\n#### {i}",
    }) for i in range(10)))
    examples = experiment.load_data(source)
    assert [e.answer for e in examples] == [str(i) for i in range(10)]
    assert "SECRET" not in repr(examples)
    torch.manual_seed(100)
    training, validation = experiment.split_data(examples, 3, 7)
    torch.manual_seed(200)
    assert (training, validation) == experiment.split_data(examples, 3, 7)
    assert {e.id for e in training}.isdisjoint(e.id for e in validation)
    with pytest.raises(ValueError, match="leave at least one"):
        experiment.split_data(examples, 10, 0)


def test_sft_masks_prompt_and_padding_but_trains_eos(tokenizer):
    examples = [experiment.Example("a", "Hello", "4"),
                experiment.Example("b", "Hello world", "8")]
    encoded = [experiment.encode_sft(e, tokenizer, "Question {question} Answer", 100) for e in examples]
    ids, labels, attention = experiment.collate(encoded, tokenizer.pad_token_id, "cpu")
    for i, example in enumerate(encoded):
        assert labels[i, :example.prompt_length].eq(-100).all()
        assert labels[i, example.prompt_length:len(example.token_ids)].equal(
            ids[i, example.prompt_length:len(example.token_ids)]
        )
        assert labels[i, len(example.token_ids) - 1] == tokenizer.eos_token_id
        assert labels[i, len(example.token_ids):].eq(-100).all()
        assert attention[i].sum() == len(example.token_ids)
    with pytest.raises(ValueError, match="No tokens were truncated"):
        experiment.encode_sft(examples[0], tokenizer, "{question}", 2)


@pytest.mark.parametrize("use_advantages", [False, True])
def test_microbatch_accumulation_matches_full_batch(tiny_train_model, tokenizer, use_advantages):
    # Unequal response lengths and a partial final microbatch exercise weighting.
    examples = [
        experiment.training_example([3, 4], [5, 1], 16),
        experiment.training_example([3], [6, 7, 1], 16),
        experiment.training_example([3, 4, 5], [1], 16),
    ]
    advantages = torch.tensor([1.0, -1.0, 0.5]) if use_advantages else None
    accumulated = copy.deepcopy(tiny_train_model)
    full = copy.deepcopy(tiny_train_model)
    before = full.transformer.wte.weight.detach().clone()
    full_result = experiment.train_update(
        full, torch.optim.SGD(full.parameters(), lr=0.01), examples,
        tokenizer.pad_token_id, 3, 1e6, advantages, 0.7,
    )
    accumulated_result = experiment.train_update(
        accumulated, torch.optim.SGD(accumulated.parameters(), lr=0.01), examples,
        tokenizer.pad_token_id, 2, 1e6, advantages, 0.7,
    )
    assert full_result["train/loss"] == pytest.approx(accumulated_result["train/loss"], abs=1e-6)
    assert not torch.equal(before, full.transformer.wte.weight)
    for a, b in zip(full.parameters(), accumulated.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_generation_left_padding_and_actual_sampled_tokens(tokenizer):
    class FakeModel(torch.nn.Linear):
        def generate(self, input_ids, attention_mask, **kwargs):
            assert input_ids.tolist() == [[3, 4], [0, 5]]
            assert attention_mask.tolist() == [[1, 1], [0, 1]]
            return torch.cat([input_ids, torch.tensor([[6, 1, 0], [7, 8, 9]])], dim=1)

    completions = experiment.generate(FakeModel(1, 1), tokenizer, [[3, 4], [5]], 3, 1.0, 16)
    assert completions[0].token_ids == [6, 1]
    assert not completions[0].truncated
    assert completions[1].token_ids == [7, 8, 9]
    assert completions[1].truncated


def test_same_answer_checker_for_direct_and_reasoning_outputs():
    for text in ("<answer>72</answer>", "working </think> <answer>72</answer>", r"\boxed{72}"):
        prediction, reward = experiment.score_completion(text, "72")
        assert prediction == "72"
        assert reward["answer_reward"] == 1
    assert experiment.score_completion("working with 72 but no final answer", "72")[1]["answer_reward"] == 0
    assert experiment.score_completion("<answer>73</answer>", "72")[1]["answer_reward"] == 0


def test_evaluation_preserves_training_rng_and_mode(monkeypatch, tmp_path, tokenizer, tiny_train_model):
    examples = [experiment.Example("a", "Hello", "2"), experiment.Example("b", "world", "4")]

    def fake_generate(*args):
        torch.rand(20)
        return [experiment.Completion("<answer>2</answer>", [1], False),
                experiment.Completion("malformed", [3, 4], True)]

    monkeypatch.setattr(experiment, "generate", fake_generate)
    args = SimpleNamespace(eval_seed=0, eval_batch_size=2, max_new_tokens=2,
                           eval_temperature=1.0, max_seq_length=16)
    torch.manual_seed(123)
    state = torch.get_rng_state().clone()
    metrics = experiment.evaluate(tiny_train_model, tokenizer, examples, "{question}", args, tmp_path / "out.jsonl")
    assert torch.equal(state, torch.get_rng_state())
    assert tiny_train_model.training
    assert metrics["pass@1"] == metrics["format_rate"] == metrics["truncation_rate"] == 0.5
    assert metrics["mean_output_tokens"] == 1.5
    assert len((tmp_path / "out.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("method", ["sft", "grpo"])
def test_end_to_end_tiny_model(tmp_path, method):
    # Exercise actual from_pretrained, generation, backward, checkpoint selection,
    # reload, and final test evaluation without network access or a GPU.
    torch.manual_seed(0)
    model_path = tmp_path / "initial"
    raw_tokenizer = Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2}, unk_token="<unk>"))
    raw_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw_tokenizer, pad_token="<pad>",
                                       eos_token="<eos>", unk_token="<unk>")
    tokenizer.save_pretrained(model_path)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=3, n_positions=256, n_embd=8, n_layer=1, n_head=2,
                                     bos_token_id=1, eos_token_id=1, pad_token_id=0))
    model.save_pretrained(model_path)
    for name, count in [("train", 6), ("test", 2)]:
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps({
            "question": f"{name} question {i}", "answer": f"SECRET REASONING\n#### {i}",
        }) for i in range(count)))
    output = tmp_path / "run"
    args = experiment.parse_args([
        "train", "--method", method, "--model", str(model_path), "--device", "cpu",
        "--train-data", str(tmp_path / "train.jsonl"), "--test-data", str(tmp_path / "test.jsonl"),
        "--output-dir", str(output), "--steps", "3", "--batch-size", "2", "--group-size", "2",
        "--microbatch-size", "1", "--val-size", "2", "--eval-batch-size", "2",
        "--max-new-tokens", "2", "--max-seq-length", "256", "--run-test",
        "--gradient-checkpointing", "--max-train-seconds", "0.000000001",
        "--eval-every-seconds", "3600",
    ])
    experiment.run(args)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["best_step"] == summary["completed_steps"] == 1
    assert summary["test_base"]["num_examples"] == summary["test_trained"]["num_examples"] == 2
    assert (output / "best_checkpoint/config.json").exists()
    assert (output / "validation_step_000000.jsonl").exists()
    assert (output / "validation_step_000001.jsonl").exists()
    assert "SECRET" not in (output / "test_trained.jsonl").read_text()
    with pytest.raises(FileExistsError):
        experiment.run(args)


def test_paired_comparison_aligns_questions_by_id(tmp_path):
    files = []
    for name, correct in [("sft", [True, True, True]), ("grpo", [False, False, False])]:
        path = tmp_path / f"{name}.jsonl"
        rows = [{"id": str(i), "answer": str(i), "correct": c} for i, c in enumerate(correct)]
        if name == "grpo":
            rows.reverse()
        path.write_text("\n".join(json.dumps(r) for r in rows))
        files.append(path)
    args = experiment.parse_args(["compare", "--sft", str(files[0]), "--grpo", str(files[1]),
                                  "--bootstrap-samples", "100"])
    result = experiment.compare(args)
    assert result["sft_minus_grpo"] == 1
    assert result["paired_bootstrap_95_ci"] == [1, 1]
    files[1].write_text(json.dumps({"id": "different", "answer": "0", "correct": True}))
    with pytest.raises(ValueError, match="same questions"):
        experiment.compare(args)
