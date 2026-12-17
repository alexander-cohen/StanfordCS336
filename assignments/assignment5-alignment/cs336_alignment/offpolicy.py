"""Section 6 importance-weighted objectives and frozen sampling-policy scores."""
import math

import torch


def policy_gradient_loss(advantages, policy_log_probs, method="none", old_log_probs=None,
                         cliprange=None, response_mask=None):
    if policy_log_probs.ndim != 2 or advantages.numel() != len(policy_log_probs):
        raise ValueError("Expected one advantage per sequence and a B x T log-probability tensor.")
    advantage = advantages.detach().reshape(-1, 1)
    if method == "none":
        return -advantage * policy_log_probs, {}
    if method not in ("noclip", "grpo", "gspo"):
        raise ValueError(f"Unknown importance reweighting method: {method}")
    if old_log_probs is None or old_log_probs.shape != policy_log_probs.shape:
        raise ValueError("Reweighting requires aligned sampling-policy log probabilities.")
    if method in ("grpo", "gspo") and (cliprange is None or not math.isfinite(cliprange) or not 0 < cliprange < 1):
        raise ValueError("Clipping epsilon must be finite and between zero and one.")
    if method == "gspo" and response_mask is None:
        raise ValueError("GSPO requires a response-only token mask.")
    mask = torch.ones_like(policy_log_probs, dtype=torch.float32) if response_mask is None else response_mask.to(device=policy_log_probs.device, dtype=torch.float32)
    if mask.shape != policy_log_probs.shape:
        raise ValueError("Response mask and log probabilities must align.")
    log_ratio = policy_log_probs.float() - old_log_probs.detach().float()
    if method == "gspo":
        lengths = mask.sum(dim=-1, keepdim=True)
        log_ratio = torch.where(mask.bool(), log_ratio, 0).sum(dim=-1, keepdim=True) / lengths.clamp_min(1)
        ratio = log_ratio.exp().expand_as(policy_log_probs)
    else:
        ratio = torch.where(mask.bool(), log_ratio, 0).exp()
    if not torch.isfinite(ratio[mask.bool()]).all():
        raise FloatingPointError("Non-finite importance ratios under the frozen sampling policy.")
    surrogate = ratio * advantage
    if method in ("grpo", "gspo"):
        surrogate = torch.minimum(surrogate, ratio.clamp(1-cliprange, 1+cliprange) * advantage)
        clipped = ((advantage > 0) & (ratio > 1+cliprange)) | ((advantage < 0) & (ratio < 1-cliprange))
        outside = (ratio < 1-cliprange) | (ratio > 1+cliprange)
    else:
        clipped = outside = torch.zeros_like(ratio, dtype=torch.bool)
    with torch.no_grad():
        count = mask.sum()
        clip_count = (clipped * mask).sum()
        outside_count = (outside * mask).sum()
        metadata = {
            "response_token_count": count,
            "clip_count": clip_count,
            "ratio_outside_clip_count": outside_count,
            "importance_ratio_sum": (ratio.detach()*mask).sum(),
            "importance_ratio_max": ratio.detach()[mask.bool()].max() if count else count.clone(),
            "clip_fraction": clip_count/count.clamp_min(1),
            "ratio_outside_clip_fraction": outside_count/count.clamp_min(1),
        }
        if method == "gspo":
            valid = mask.sum(dim=-1) > 0
            metadata["sequence_clip_count"] = (clipped[:,0] & valid).sum()
            metadata["sequence_count"] = valid.sum()
    return -surrogate, metadata


def sampling_policy_log_probs(model, tokenizer, prompts, responses, microbatch_size):
    """Score ALL responses before the first update; the returned CPU tensor is frozen."""
    from .train_util import tokenizer_prompt_and_output, get_response_log_probs
    if microbatch_size < 1:
        raise ValueError("Scoring microbatch size must be positive.")
    tokens = tokenizer_prompt_and_output(prompts, responses, tokenizer)
    device = next(model.parameters()).device
    scores = []
    with torch.no_grad():
        for start in range(0, len(prompts), microbatch_size):
            result = get_response_log_probs(model,
                tokens["input_ids"][start:start+microbatch_size].to(device),
                tokens["labels"][start:start+microbatch_size].to(device))
            scores.append(result["log_probs"].detach().float().cpu())
    return torch.cat(scores, dim=0)


def combine_policy_metadata(items):
    """Aggregate exact count numerators, avoiding means of unequal microbatches."""
    if not items:
        return {}
    names = ("response_token_count", "clip_count", "ratio_outside_clip_count",
             "importance_ratio_sum", "sequence_clip_count", "sequence_count")
    result = {name: sum(float(item.get(name, 0)) for item in items) for name in names}
    count = result["response_token_count"]
    result["importance_ratio_max"] = max(float(item.get("importance_ratio_max", 0)) for item in items)
    for name, numerator in (("clip_fraction", "clip_count"),
                            ("ratio_outside_clip_fraction", "ratio_outside_clip_count"),
                            ("importance_ratio_mean", "importance_ratio_sum")):
        result[name] = result[numerator]/count if count else None
    result["sequence_clip_fraction"] = result["sequence_clip_count"]/result["sequence_count"] if result["sequence_count"] else None
    return result
