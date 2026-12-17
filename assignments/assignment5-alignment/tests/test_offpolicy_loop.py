from types import SimpleNamespace

import pytest
import torch

from cs336_alignment import section6_training as loop


@pytest.mark.parametrize("method",["none","noclip","grpo","gspo"])
def test_whole_rollout_scores_are_frozen_before_32_optimizer_updates(monkeypatch,method):
    events=[]
    current=SimpleNamespace(version=0)
    cached=torch.arange(256,dtype=torch.float32).reshape(256,1)
    original=cached.clone()
    def score(*args):
        events.append("score_all_256")
        assert current.version==0
        return cached
    def step(model,tokenizer,optimizer,accumulation,max_norm,reward,prompts,responses,answers,group_size,**kwargs):
        assert accumulation==4 and len(responses)==group_size==8
        if method!="none":
            start=model.version*8
            torch.testing.assert_close(kwargs["old_log_probs"],original[start:start+8])
        else:
            assert kwargs["old_log_probs"] is None
        model.version+=1
        events.append("update")
        return torch.tensor(.1),{
            "rewards_metadata":{"mean_reward":.5,"mean_format_reward":1.},
            "advantages_metadata":{"reward_mean_per_rollout":torch.tensor([[.5]])},
            "policy_gradient_loss_metadata":{},"grad_norm":torch.tensor(1.),
            "train/entropy_token_count":8,"train/token_entropy":.2,
            "train/active_response_fraction":1.,"train/mixed_reward_group_fraction":1.,
            "train/pruned_response_count":0,"train/forward_microbatches":2,
        }
    monkeypatch.setattr(loop,"sampling_policy_log_probs",score)
    monkeypatch.setattr(loop.train_util,"grpo_train_step",step)
    callbacks=[]
    result=loop.train_rollout_batch(current,None,None,["p"]*256,["r"]*256,["a"]*256,
        8,8,2,1.,None,method,.2,callbacks.append)
    assert current.version==32 and len(callbacks)==32
    assert [x["minibatch_offset"] for x in callbacks]==list(range(1,33))
    assert events==(["score_all_256"] if method!="none" else [])+["update"]*32
    assert result["train/optimizer_updates_in_rollout_batch"]==32
    assert result["train/forward_microbatches"]==64
    assert result["train/pass@1"]==.5 and result["train/pass@8"]==1.
    torch.testing.assert_close(cached,original,atol=0,rtol=0)


def test_optimizer_minibatches_cannot_split_response_groups():
    with pytest.raises(ValueError,match="complete response groups"):
        loop.train_rollout_batch(None,None,None,["p"]*16,["r"]*16,["a"]*16,
            8,4,1,1.,None,"none",None)
