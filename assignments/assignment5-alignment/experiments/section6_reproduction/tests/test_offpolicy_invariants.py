import copy
import math

import pytest
import torch

from cs336_alignment.offpolicy import policy_gradient_loss, sampling_policy_log_probs, combine_policy_metadata
from cs336_alignment.train_util import grpo_train_step
from cs336_alignment.train_util import get_response_log_probs


def test_low_precision_model_logits_produce_float32_log_probabilities():
    from types import SimpleNamespace
    logits=torch.tensor([[[1.,2.,3.],[3.,1.,2.]]],dtype=torch.bfloat16)
    model=lambda inputs:SimpleNamespace(logits=logits)
    result=get_response_log_probs(model,torch.zeros(1,2,dtype=torch.long),torch.tensor([[2,0]]))
    assert result['log_probs'].dtype==torch.float32
    expected=torch.log_softmax(logits.float(),dim=-1).gather(-1,torch.tensor([[[2],[0]]])).squeeze(-1)
    torch.testing.assert_close(result['log_probs'],expected)


def test_clipping_stops_only_the_incentivized_direction_and_detaches_old_scores():
    current = torch.log(torch.tensor([[1.4], [.6], [.6], [1.4]])).requires_grad_()
    old = torch.zeros_like(current, requires_grad=True)
    advantages = torch.tensor([1., -1., 1., -1.], requires_grad=True)
    loss, stats = policy_gradient_loss(advantages, current, "grpo", old, .2)
    loss.sum().backward()
    torch.testing.assert_close(current.grad[:,0], torch.tensor([0.,0.,-.6,1.4]))
    assert old.grad is None and advantages.grad is None
    assert stats["clip_fraction"] == .5
    assert stats["ratio_outside_clip_fraction"] == 1


def test_gspo_geometric_mean_ignores_prompt_padding_and_backpropagates_once():
    current = torch.tensor([[20., math.log(1.02), math.log(1.03), -50.]], requires_grad=True)
    old = torch.zeros_like(current, requires_grad=True)
    mask = torch.tensor([[0,1,1,0]])
    loss, _ = policy_gradient_loss(torch.tensor([1.]), current, "gspo", old, .1, mask)
    objective = (loss*mask).sum()/mask.sum()
    objective.backward()
    ratio = math.sqrt(1.02*1.03)
    torch.testing.assert_close(objective, torch.tensor(-ratio))
    torch.testing.assert_close(current.grad, torch.tensor([[0.,-ratio/2,-ratio/2,0.]]))
    assert old.grad is None


def test_clip_statistics_use_token_counts():
    result = combine_policy_metadata([
        {"response_token_count": 2, "clip_count": 2},
        {"response_token_count": 8, "clip_count": 0},
    ])
    assert result["clip_fraction"] == .2


def test_unclipped_nonfinite_ratio_is_explicit_divergence():
    with pytest.raises(FloatingPointError):
        policy_gradient_loss(torch.ones(1), torch.tensor([[1000.]]), "noclip", torch.zeros(1,1))


def reward(response, ground_truth):
    value = float(response == "world")
    return {"reward":value,"format_reward":1.,"answer_reward":value}


@pytest.mark.parametrize("method", ["noclip", "grpo", "gspo"])
def test_pruning_and_microbatch_partition_preserve_offpolicy_update(tiny_train_model, tokenizer, method):
    prompts = ["Hello"]*8
    responses = ["world","test","test","test","world","world","world","a test"]
    old = sampling_policy_log_probs(tiny_train_model,tokenizer,prompts,responses,2)
    original = old.clone()
    models = [copy.deepcopy(tiny_train_model),copy.deepcopy(tiny_train_model)]
    losses = []
    for model, accumulation, prune in zip(models,(8,2),(True,False)):
        loss, _ = grpo_train_step(model,tokenizer,torch.optim.SGD(model.parameters(),lr=.001),
            accumulation,1.,reward,prompts,responses,["42"]*8,2,
            importance_reweighting_method=method,old_log_probs=old,cliprange=.1,
            prune_zero_advantages=prune)
        losses.append(loss)
    torch.testing.assert_close(losses[0],losses[1],atol=1e-6,rtol=1e-5)
    for first,second in zip(models[0].parameters(),models[1].parameters()):
        torch.testing.assert_close(first,second,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(old,original,rtol=0,atol=0)
    assert not old.requires_grad
