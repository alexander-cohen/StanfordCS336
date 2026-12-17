import copy
from types import SimpleNamespace

import pytest
import torch

from cs336_alignment import train_util, training_loop


class Tokenizer:
    def encode(self, text):
        return {"P": [7], "a": [1], "b": [2, 3], "c": [4], "d": [5, 6]}[text]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(64).reshape(8, 8).float() / 50)
        self.forward_batches = []

    def forward(self, input_ids):
        self.forward_batches.append(len(input_ids))
        return SimpleNamespace(logits=self.table[input_ids])


def step(model, optimizer, algorithm="grpo", accumulation=2, prune=True, values=(1, 0, 0, 0)):
    def reward(response, truth):
        value = dict(zip(["a", "b", "c", "d"], values))[response]
        return {"reward": value, "answer_reward": value, "format_reward": 1.0}
    return train_util.grpo_train_step(
        model, Tokenizer(), optimizer, 4 // accumulation if accumulation > 0 and 4 % accumulation == 0 else accumulation, None, reward,
        ["P"] * 4, ["a", "b", "c", "d"], ["1"] * 4, 2,
        **training_loop.algorithm_settings(algorithm, 4, 8),
        prune_zero_advantages=prune,
    )


@pytest.mark.parametrize("accumulation,expected", [(1, [4]), (2, [2, 2]), (4, [1, 1, 1, 1])])
def test_accumulation_count_means_number_of_microbatches(accumulation, expected):
    model = Model()
    step(model, torch.optim.SGD(model.parameters(), lr=0.01), accumulation=accumulation,
         values=(1, 0, 1, 0))
    assert model.forward_batches == expected


@pytest.mark.parametrize("algorithm", list(training_loop.ALGORITHMS))
@pytest.mark.parametrize("accumulation", [1, 2, 4])
def test_pruning_and_accumulation_preserve_full_batch_update(algorithm, accumulation):
    pruned, dense = Model(), Model()
    pruned_loss, metadata = step(pruned, torch.optim.SGD(pruned.parameters(), lr=0.03),
                                 algorithm, accumulation, True)
    dense_loss, _ = step(dense, torch.optim.SGD(dense.parameters(), lr=0.03),
                        algorithm, 1, False)
    torch.testing.assert_close(pruned_loss, dense_loss)
    torch.testing.assert_close(pruned.table, dense.table)
    expected_active = 1 if algorithm == "rft" else 2
    assert sum(pruned.forward_batches) == expected_active
    assert metadata["train/active_response_fraction"] == expected_active / 4
    assert all(parameter.grad is None for parameter in pruned.parameters())


def test_all_zero_pruned_batch_preserves_adam_momentum_and_weight_decay():
    pruned, dense = Model(), Model()
    optimizers = [torch.optim.AdamW(m.parameters(), lr=0.02, weight_decay=0.1) for m in (pruned, dense)]
    for model, optimizer in zip((pruned, dense), optimizers):
        step(model, optimizer, prune=False, values=(1, 0, 1, 0))
        model.forward_batches.clear()
    before = pruned.table.detach().clone()
    _, metadata = step(pruned, optimizers[0], prune=True, values=(0, 0, 0, 0))
    step(dense, optimizers[1], prune=False, values=(0, 0, 0, 0))
    torch.testing.assert_close(pruned.table, dense.table)
    assert not torch.equal(before, pruned.table)  # Momentum still takes a step.
    assert pruned.forward_batches == []
    assert metadata["train/token_entropy"] is None
    assert metadata["train/entropy_token_count"] == 0
    assert metadata["train/forward_microbatches"] == 0


def test_maxrl_all_zero_groups_have_finite_zero_advantages():
    advantages, _ = train_util.compute_group_normalized_rewards_grpo(
        torch.zeros(8), 4, advantage_normalizer="mean",
    )
    assert torch.isfinite(advantages).all()
    assert torch.equal(advantages, torch.zeros(8))


@pytest.mark.parametrize("accumulation", [0, 3, 8])
def test_invalid_accumulation_count_is_rejected(accumulation):
    model = Model()
    with pytest.raises(ValueError, match="Microbatch size"):
        step(model, torch.optim.SGD(model.parameters(), lr=0.01), accumulation=accumulation)


def test_normal_training_argument_keeps_response_microbatch_meaning():
    normal, dense = Model(), Model()
    results = []
    def reward(response, truth):
        value = int(response in ("a", "c"))
        return {"reward": value, "answer_reward": value, "format_reward": 1.0}
    for model, microbatch in ((normal, 1), (dense, 4)):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
        results.append(train_util.grpo_train_step(
            model, Tokenizer(), optimizer, microbatch, None, reward,
            ["P"] * 4, ["a", "b", "c", "d"], ["1"] * 4, 2))
    assert normal.forward_batches == [1, 1, 1, 1]
    assert dense.forward_batches == [4]
    assert results[0][1]["train/microbatch_size"] == 1
    assert results[0][1]["train/gradient_accumulation_steps"] == 4
    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(normal.table, dense.table)
