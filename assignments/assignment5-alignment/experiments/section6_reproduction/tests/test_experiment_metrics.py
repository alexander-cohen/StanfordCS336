import math
import json
from types import SimpleNamespace

import pytest
import torch

from cs336_alignment import train_util, training_loop


def test_logged_entropy_weights_response_tokens_and_excludes_padding():
    class Tokenizer:
        def encode(self, text):
            return {"prompt": [3], "short": [1], "long": [2, 1]}[text]

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            logits = torch.zeros(4, 4)
            logits[3] = torch.tensor([0.0, 1.0, 2.0, 3.0])
            logits[2] = torch.tensor([0.0, 0.0, 0.0, 2.0])
            self.table = torch.nn.Parameter(logits)

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.table[input_ids])

    model = Model()
    probabilities = model.table.detach().softmax(-1)
    entropy = -(probabilities * probabilities.log()).sum(-1)
    # There are two first-response predictions conditioned on token 3 and
    # one additional response prediction conditioned on token 2. The padded
    # position has a different distribution and must not affect the mean.
    expected = (2 * entropy[3] + entropy[2]) / 3

    def reward(response, ground_truth):
        value = float(response == "short")
        return {"reward": value, "format_reward": 1.0, "answer_reward": value}

    _, metadata = train_util.grpo_train_step(
        model, Tokenizer(), torch.optim.SGD(model.parameters(), lr=0.0),
        1, 1.0, reward, ["prompt", "prompt"], ["short", "long"], ["1", "1"], 2,
    )
    assert float(metadata["train/token_entropy"]) == pytest.approx(float(expected))
    assert not metadata["train/token_entropy"].requires_grad
    assert math.isfinite(float(metadata["grad_norm"]))
    # The actual metadata contains GPU-style tensors and max/min return tuples;
    # the local JSON log must accept these without relying on W&B conversion.
    json.dumps(training_loop.json_value(metadata))
