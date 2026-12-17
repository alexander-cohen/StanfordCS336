import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizer, PreTrainedModel
import pprint
import numpy as np
from typing import Callable, Literal


def get_auto_device() -> torch.device:
    """ 
    Select first available out of cuda -> mps -> cpu
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def tokenizer_prompt_and_output(
        prompt_strs: list[str], 
        output_strs: list[str], 
        tokenizer: PreTrainedTokenizer 
) -> dict[str, torch.Tensor]:
    """
    prompt_strs: Prompt strings 
    output_strs: Output strings
    tokenizer: Tokenizer to use

    Let prompt_and_output_lens be a list containing lengths of concatenated tokenized prompt and output strings.

    Returns: A dict[str, Tensor] dictionary containing 
    - input_ids: Tensor of shape (batch_size, max(prompt_and_output_lens)-1) with tokenized prompt + output, with no tokens inbetween them, and padded on the right with zeros
    - labels: Tensor of shape (batch_size, max(prompt_and_output_lens)-1): shifted input ids (for next token prediction)
    - response_mask:  Tensor of shape (batch_size, max(prompt_and_output_lens)-1) aligned with labels, with 0 if token is in prompt and 1 if it is in output
    """
    prompt_tok = [tokenizer.encode(prompt_str) for prompt_str in prompt_strs]
    output_tok = [tokenizer.encode(output_str) for output_str in output_strs]
    prompt_lens = map(lambda x: len(x), prompt_tok)
    output_lens = map(lambda x: len(x), output_tok)
    full_len = [pl + ol for pl, ol in zip(prompt_lens, output_lens)]
    max_len = max(full_len)
    
    full_padded_toks = torch.asarray([pt + ot + [0 for _ in range(max_len - full_len)] for pt, ot, full_len in zip(prompt_tok, output_tok, full_len)])
    full_response_mask = torch.asarray([[0 for _ in range(len(pt))] + \
                                    [1 for _ in range(len(ot))] + \
                                    [0 for _ in range(max_len - full_len)] for pt, ot, full_len in zip(prompt_tok, output_tok, full_len)])

   

    return {
        "input_ids": full_padded_toks[:,:-1],
        "labels": full_padded_toks[:,1:], 
        "response_mask": full_response_mask[:,1:]
    }
def get_entropy(logprobs, dim):
    return - torch.sum(logprobs * torch.exp(logprobs), dim=dim)



def get_response_log_probs(
        model: PreTrainedModel, 
        input_ids: torch.Tensor, 
        labels: torch.Tensor, 
        return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """
    model: A base model
    input_ids: a (batch_size, sequence_length, vocab_size) tensor 
    labels: a (batch_size, sequence_length, vocab_size) tensor


    Return dict[str, Tensor] with entries
    - log_probs: A tensor with dimensions (batch_size, sequence_length) showing model's log prob of label given inputs 
    - token_entropy (optional): A tensor with dimensions (batch_size, sequence_length) showing entropy of output dist for this token
    """


    outputs = model(input_ids)
    logits = outputs.logits  # Shape: [batch_size, sequence_length, vocab_size]

    # Preserve sub-bfloat16 changes in importance ratios (GSPO epsilon=3e-4).
    log_probs = F.log_softmax(logits.float(), dim=-1)
    target_log_probs = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    out_dict = {"log_probs": target_log_probs}

    if return_token_entropy: 
        token_entropy = get_entropy(log_probs, dim=-1)
        out_dict["token_entropy"] = token_entropy

    return out_dict




def compute_rollout_rewards(
        reward_fn: Callable[[str, str], dict[str, float]], 
        rollout_responses: list[str], 
        repeated_ground_truths: list[str], 
        device = None
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Helper funciton that computes rewards for a list of rollout responses, along with metadata for the reward components
    reward_fn: Scores the rollout responses against the ground truths, producing a dict with keys ``reward'', ``format_reward'', and ``answer_reward''
    rollout_responses: list[str] rollouts from the policy. length is rollout_batch_size = n_prompts_per_rollout_batch * group_size
    repeated_ground_truths: the ground gruths for the examples. the length of this list is rollout_batch_size, because the ground truth for each example is repeated group_size times

    Returns: 
    raw_rewards, a tuple of size (rollout_batch_size,). unnormalized rewards for each rollout response. 
    metadata: Reward statistics to log. Include the mean total and format rewards over the whole batch.
    """

    all_reward = [reward_fn(rollout, ground_truth) for (rollout, ground_truth) in zip(rollout_responses, repeated_ground_truths)]
    raw_reward = [d["reward"] for d in all_reward]
    format_reward = [d["format_reward"] for d in all_reward]

    mean_raw_reward = np.mean(raw_reward)
    mean_format_reward = np.mean(format_reward)

    return torch.tensor(raw_reward, dtype=torch.float32, device=device), {"mean_reward": mean_raw_reward, "mean_format_reward": mean_format_reward}

def compute_group_normalized_rewards_grpo(
        raw_rewards: torch.Tensor, 
        group_size: int, 
        baseline: Literal["mean", "none"] = "mean",
        advantage_eps: float = 1e-6, 
        advantage_normalizer: Literal["std", "none", "mean"] = "std",
): 
    """
    Compute advantages by applying the requested baseline and normalization within each group
    Args: 
    raw_rewards: (rollout_batch_size,) tensor. Unnormalized rewards for each rollout response, where rollout_batch_size = n_prompts_per_rollout_batch * group_size
    group_size: Number of responses per question (group)
    baseline: Literal["mean", "none"] (For now only support mean, which subtracts per-group reward. )
    advantage_eps: Small constant to avoid division by zero 
    advantage_normalizer: Literal["std", "none", "mean"] Support std, which divides by the per-group std. 

    Returns: 
    advantages: shape (rollout_batch_size,). Group normalized rewards for each rollout batch.
    metadata: dict 
    - reward_mean_per_rollout
    - reward_std_per_rollout
    - max_reward_per_rollout
    - min_reward_per_rollout
    """

    if baseline not in ("mean", "none"):
        raise ValueError(f"Unknown baseline: {baseline}")
    if advantage_normalizer not in ("std", "none", "mean"):
        raise ValueError(f"Unknown advantage normalizer: {advantage_normalizer}")
    if raw_rewards.ndim != 1 or group_size < 1 or len(raw_rewards) == 0:
        raise ValueError("Rewards must be a nonempty vector and group size positive.")
    if advantage_eps <= 0:
        raise ValueError("advantage_eps must be positive.")

    batch_size = len(raw_rewards)
    if batch_size % group_size:
        raise ValueError("Reward count must be divisible by group size.")
    num_prompts = batch_size // group_size
    
    # reshape into a matrix with prompts vs. group
    rewards_mat = raw_rewards.reshape(num_prompts, group_size) 
    mean = torch.mean(rewards_mat, dim=1, keepdim = True)
    std = torch.std(rewards_mat, dim=1, keepdim=True) if group_size > 1 else torch.zeros_like(mean)
    normalized = rewards_mat - mean if baseline == "mean" else rewards_mat
    if advantage_normalizer == "std":
        normalized = normalized / (std + advantage_eps)
    elif advantage_normalizer == "mean":
        normalized = normalized / (mean + advantage_eps)

    metadata = {
        "reward_mean_per_rollout": mean,
        "reward_std_per_rollout": std,
        "max_reward_per_rollout": torch.max(rewards_mat, dim=1, keepdim = True), 
        "min_reward_per_rollout": torch.min(rewards_mat, dim=1, keepdim = True), 
    }
    return normalized.view(-1), metadata

def compute_policy_gradient_loss(
        raw_rewards_or_advantages: torch.Tensor,
        policy_log_probs: torch.Tensor,
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
        old_log_probs: torch.Tensor | None = None,
        cliprange: float | None = None,
        response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Compute the policy gradient loss at each token using the requested importance reweighting method.

    Args:
    raw_rewards_or_advantages: (batch_size,) or (batch_size, 1) tensor.
        Raw reward or already-normalized advantage for each rollout response.
    policy_log_probs: (batch_size, sequence_length) tensor.
        Log probabilities of the tokens under the current policy.
    importance_reweighting_method: "none" for no reweighting, "noclip" for
        reweighting without clipping, "grpo" for token-level reweighting and
        clipping, or "gspo" for sequence-level reweighting and clipping.
    old_log_probs: (batch_size, sequence_length) tensor.
        Log probabilities under the rollout policy. Required for all
        importance reweighting methods except "none".
    cliprange: Clipping parameter epsilon. Required for "grpo" and "gspo".
    response_mask: Optional (batch_size, sequence_length) tensor selecting
        response tokens. Required for GSPO response-only sequence averaging.

    Returns:
    per_token_policy_gradient_loss: (batch_size, sequence_length) tensor.
        Per-token losses, to be aggregated in the training loop.
    metadata: Dictionary of diagnostic tensors, such as clipping statistics.
    """

    from .offpolicy import policy_gradient_loss
    return policy_gradient_loss(raw_rewards_or_advantages, policy_log_probs,
        importance_reweighting_method, old_log_probs, cliprange, response_mask)


def aggregate_loss_across_microbatch_sequence(
        per_token_policy_gradient_loss: torch.Tensor,
        mask: torch.Tensor,
) -> torch.Tensor:
    """
    Aggregate per-token losses by averaging over included tokens within each
    sequence, then averaging across sequences.

    Args:
    per_token_policy_gradient_loss: (batch_size, sequence_length) tensor.
        Per-token policy gradient losses.
    mask: (batch_size, sequence_length) tensor.
        1 for tokens included in the loss and 0 for prompt or padding tokens.

    Returns:
    loss: Scalar tensor containing the average per-sequence loss.
        Sequences with no included tokens contribute zero. Preserves the
        computation graph so backward can be called.
    """
    seq_lens = mask.sum(dim=-1).clamp_min(1)
    per_sequence_loss = (per_token_policy_gradient_loss * mask).sum(dim=-1) / seq_lens
    return per_sequence_loss.mean()


def aggregate_loss_across_microbatch(
        per_token_policy_gradient_loss: torch.Tensor,
        mask: torch.Tensor,
        loss_normalization: Literal["sequence", "constant"] = "sequence",
        normalization_constant: int | None = None,
) -> torch.Tensor:
    """Aggregate a microbatch; constant normalization uses the full-batch Z."""
    if loss_normalization == "sequence":
        return aggregate_loss_across_microbatch_sequence(per_token_policy_gradient_loss, mask)
    if loss_normalization == "constant":
        if normalization_constant is None or normalization_constant <= 0:
            raise ValueError("Constant normalization requires a positive full-batch normalizer.")
        return (per_token_policy_gradient_loss * mask).sum() / normalization_constant
    raise ValueError(f"Unknown loss normalization: {loss_normalization}")


def grpo_train_step(
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        optimizer: torch.optim.Optimizer,
        gradient_accumulation_steps: int,
        max_grad_norm: float | None,
        reward_fn: Callable[[str, str], dict[str, float]],
        repeated_prompts: list[str],
        rollout_responses: list[str],
        repeated_ground_truths: list[str],
        group_size: int,
        baseline: Literal["mean", "none"] = "mean",
        advantage_eps: float = 1e-6,
        advantage_normalizer: Literal["std", "none", "mean"] = "std",
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
        old_log_probs: torch.Tensor | None = None,
        cliprange: float | None = None,
        loss_normalization: Literal["sequence", "constant"] = "sequence",
        normalization_constant: int | None = None,
        *,
        prune_zero_advantages: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Take one on-policy optimizer step for GRPO, Dr. GRPO, RFT, or MaxRL.

    The historical gradient_accumulation_steps argument is a response
    microbatch size in this codebase. Keep that meaning for existing normal
    training callers. Off-policy callers convert their accumulation count to
    a response microbatch size before calling this shared optimizer step.
    Zero-advantage responses are skipped without changing
    the original full-batch loss denominator. Pruning reduces forward passes;
    it does not increase the weight of the retained responses.

    Token entropy is measured over response tokens actually passed through the
    model. With pruning enabled this means nonzero-advantage responses. An
    empty active set reports entropy=None, rather than a fictitious zero.
    """
    batch_size = len(rollout_responses)
    if batch_size == 0 or not (len(repeated_prompts) == len(repeated_ground_truths) == batch_size):
        raise ValueError("Prompts, responses, and answers must have the same nonzero length.")
    if group_size < 1 or batch_size % group_size:
        raise ValueError("Batch size must be divisible by group size.")
    if gradient_accumulation_steps < 1 or batch_size % gradient_accumulation_steps:
        raise ValueError("Microbatch size must be positive and divide the full batch size.")
    if importance_reweighting_method not in ("none", "noclip", "grpo", "gspo"):
        raise ValueError("Unknown importance reweighting method.")
    if importance_reweighting_method != "none" and old_log_probs is None:
        raise ValueError("Off-policy importance weighting requires frozen sampling-policy log probabilities.")
    if loss_normalization not in ("sequence", "constant"):
        raise ValueError(f"Unknown loss normalization: {loss_normalization}")
    if loss_normalization == "constant" and (normalization_constant is None or normalization_constant <= 0):
        raise ValueError("Constant normalization requires a positive full-batch normalizer.")

    device = next(model.parameters()).device
    raw_rewards, rewards_metadata = compute_rollout_rewards(
        reward_fn, rollout_responses, repeated_ground_truths, device,
    )
    advantages, advantages_metadata = compute_group_normalized_rewards_grpo(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer,
    )
    # Tokenize the original batch so pruning cannot alter response masks.
    tokens = tokenizer_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    input_ids = tokens["input_ids"].to(device)
    labels = tokens["labels"].to(device)
    response_mask = tokens["response_mask"].to(device)
    if old_log_probs is not None:
        if old_log_probs.ndim != 2 or old_log_probs.shape[0] != batch_size or old_log_probs.shape[1] < labels.shape[1]:
            raise ValueError("Sampling-policy log probabilities must align with this response batch.")
        old_log_probs = old_log_probs[:, :labels.shape[1]].detach().to(device)
    active = torch.nonzero(advantages != 0, as_tuple=True)[0]
    retained = active if prune_zero_advantages else torch.arange(batch_size, device=device)
    microbatch_size = gradient_accumulation_steps
    accumulation_passes = batch_size // microbatch_size
    optimizer.zero_grad(set_to_none=True)
    accumulated_loss = torch.zeros((), device=device, dtype=torch.float32)
    entropy_sum = torch.zeros((), device=device, dtype=torch.float32)
    entropy_token_count = response_mask[retained].sum()
    forwards = 0
    policy_metadata = {}
    policy_parts = []

    for start in range(0, len(retained), microbatch_size):
        indices = retained[start:start + microbatch_size]
        mask = response_mask[indices]
        input_ids_microbatch = input_ids[indices]
        labels_microbatch = labels[indices]
        stats = get_response_log_probs(model, input_ids_microbatch, labels_microbatch, return_token_entropy=True)
        # Drop the unused entropy autograd branch before backward: the metric
        # must not retain a second full-vocabulary graph between microbatches.
        entropy_sum += (stats.pop("token_entropy").detach().float() * mask).sum()
        per_token_loss, policy_metadata = compute_policy_gradient_loss(
            advantages[indices], stats["log_probs"], importance_reweighting_method,
            old_log_probs[indices] if old_log_probs is not None else None,
            cliprange, mask,
        )
        if policy_metadata:
            policy_parts.append(policy_metadata)
        loss = aggregate_loss_across_microbatch(
            per_token_loss, mask, loss_normalization, normalization_constant,
        )
        if loss_normalization == "sequence":
            loss = loss * (len(indices) / batch_size)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite policy gradient loss.")
        # For constant normalization, each chunk already uses global Z.
        accumulated_loss += loss.detach().float()
        loss.backward()
        forwards += 1

    if len(retained) == 0:
        # A dense zero-gradient LM step still updates Adam momentum and weight
        # decay. Materialize those zero gradients so pruning preserves that
        # behavior, rather than silently skipping the optimizer update.
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.zeros_like(parameter)
    total_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm if max_grad_norm is not None else float("inf"),
    )
    if not torch.isfinite(total_norm):
        raise FloatingPointError("Non-finite policy gradient norm.")
    if policy_parts:
        from .offpolicy import combine_policy_metadata
        policy_metadata = combine_policy_metadata(policy_parts)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    token_count = int(entropy_token_count.item())
    reward_groups = raw_rewards.reshape(-1, group_size)
    mixed_groups = reward_groups.amax(dim=1) != reward_groups.amin(dim=1)
    return accumulated_loss, {
        "rewards_metadata": rewards_metadata,
        "advantages_metadata": advantages_metadata,
        "policy_gradient_loss_metadata": policy_metadata,
        "grad_norm": total_norm,
        "train/token_entropy": entropy_sum / token_count if token_count else None,
        "train/token_entropy_scope": "nonzero_advantage_responses" if prune_zero_advantages else "all_responses",
        "train/entropy_token_count": token_count,
        "train/active_response_fraction": len(active) / batch_size,
        "train/mixed_reward_group_fraction": mixed_groups.float().mean(),
        "train/pruned_response_count": batch_size - len(retained),
        "train/forward_microbatches": forwards,
        "train/microbatch_size": microbatch_size,
        "train/gradient_accumulation_steps": accumulation_passes,
    }
