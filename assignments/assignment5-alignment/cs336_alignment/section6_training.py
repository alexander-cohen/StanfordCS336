"""Off-policy experiments with a frozen sampling policy for each inference batch."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import wandb

from . import checkpoint, drgrpo_grader, train_util, vllm_utils
from .offpolicy import combine_policy_metadata, sampling_policy_log_probs
from .training_loop import completion_statistics, extract_answer_gsm8k, json_value, perform_validation


def dump(path, value):
    temporary = Path(str(path)+".tmp")
    temporary.write_text(json.dumps(json_value(value),indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def train_rollout_batch(model, tokenizer, optimizer, prompts, responses, ground_truths,
                        group_size, train_batch_size, accumulation_steps, max_grad_norm,
                        reward_fn, method, cliprange, step_callback=None):
    """One pass over contiguous, complete response groups; no old-score refresh."""
    if len(responses) % train_batch_size or train_batch_size % group_size:
        raise ValueError("Minibatches must partition the rollout into complete response groups.")
    if train_batch_size % accumulation_steps:
        raise ValueError("Accumulation steps must divide the optimizer minibatch.")
    before = time.perf_counter()
    old = None if method == "none" else sampling_policy_log_probs(
        model,tokenizer,prompts,responses,train_batch_size//accumulation_steps)
    scoring_seconds = time.perf_counter()-before
    pieces = []
    for start in range(0,len(responses),train_batch_size):
        end = start+train_batch_size
        loss, metadata = train_util.grpo_train_step(
            model,tokenizer,optimizer,train_batch_size//accumulation_steps,max_grad_norm,reward_fn,
            prompts[start:end],responses[start:end],ground_truths[start:end],group_size,
            importance_reweighting_method=method,
            old_log_probs=old[start:end] if old is not None else None,cliprange=cliprange)
        plain = json_value(metadata)
        plain["loss"] = float(loss.detach())
        plain["minibatch_offset"] = start//train_batch_size+1
        pieces.append(plain)
        if step_callback is not None:
            step_callback(plain)
    count = sum(m["train/entropy_token_count"] for m in pieces)
    policies = [m["policy_gradient_loss_metadata"] for m in pieces if m["policy_gradient_loss_metadata"]]
    policy = combine_policy_metadata(policies)
    means = [value for m in pieces for value in m["advantages_metadata"]["reward_mean_per_rollout"]]
    out = {
        "train/accumulated-loss": float(np.mean([m["loss"] for m in pieces])),
        "train/pass@1": float(np.mean([m["rewards_metadata"]["mean_reward"] for m in pieces])),
        "train/mean_format_reward": float(np.mean([m["rewards_metadata"]["mean_format_reward"] for m in pieces])),
        "train/grad_norm": float(np.mean([m["grad_norm"] for m in pieces])),
        "train/grad_norm_max": max(m["grad_norm"] for m in pieces),
        "train/token_entropy": sum((m["train/token_entropy"] or 0)*m["train/entropy_token_count"] for m in pieces)/count if count else None,
        "train/entropy_token_count": count,
        "train/token_entropy_scope": "nonzero_advantage_responses",
        "train/active_response_fraction": float(np.mean([m["train/active_response_fraction"] for m in pieces])),
        "train/mixed_reward_group_fraction": float(np.mean([m["train/mixed_reward_group_fraction"] for m in pieces])),
        "train/pruned_response_count": sum(m["train/pruned_response_count"] for m in pieces),
        "train/forward_microbatches": sum(m["train/forward_microbatches"] for m in pieces),
        "train/microbatch_size": train_batch_size//accumulation_steps,
        "train/gradient_accumulation_steps": accumulation_steps,
        "train/optimizer_updates_in_rollout_batch": len(pieces),
        "train/clip_fraction": policy.get("clip_fraction",0 if count else None),
        "train/ratio_outside_clip_fraction": policy.get("ratio_outside_clip_fraction"),
        "train/importance_ratio_mean": policy.get("importance_ratio_mean"),
        "train/importance_ratio_max": policy.get("importance_ratio_max"),
        "train/sequence_clip_fraction": policy.get("sequence_clip_fraction"),
        "train/clip_metric_scope": "nonzero_advantage_response_tokens",
        "advantages_metadata": {"reward_mean_per_rollout":means},
        "time/sampling_policy_scoring_seconds": scoring_seconds,
    }
    out["train/mean_reward"] = out["train/pass@1"]
    out[f"train/pass@{group_size}"] = float(np.mean([value[0] > 0 for value in means]))
    return out


def multisample_validation(server, dataset, prompt_text, params, reward_fn, tokenizer, output_path, n=8):
    if n != 8:
        raise ValueError("This diagnostic is specifically defined for eight responses per question.")
    prompts = [prompt_text.format(question=row["question"]) for row in dataset]
    answers = [extract_answer_gsm8k(row["answer"]) for row in dataset]
    responses = server.generate_completions(prompts,{**params,"n":n,"seed":1729},batch_size=16)
    if len(responses) != len(dataset)*n:
        raise RuntimeError("Multisample validation returned an unexpected response count.")
    rows = []
    all_rewards = []
    for i,(question,answer) in enumerate(zip(dataset,answers)):
        group = responses[i*n:(i+1)*n]
        grades = [reward_fn(response.text,answer) for response in group]
        scores = [float(grade["answer_reward"]) for grade in grades]
        all_rewards.append(scores)
        rows.append({"question":question["question"],"ground_truth":answer,
                     "responses":[r.text for r in group],"scores":scores,"grades":grades})
    dump(output_path,rows)
    scores = np.asarray(all_rewards)
    return {"val8/pass@1":float(scores.mean()),"val8/pass@8":float((scores.max(axis=1)>0).mean()),
            "val8/mixed_reward_group_fraction":float(((scores.min(axis=1)==0)&(scores.max(axis=1)==1)).mean()),
            "val8/num_questions":len(dataset),"val8/samples_per_question":n,"val8/decoding_seed":1729,
            **{f"val8/{k}":v for k,v in completion_statistics(responses,tokenizer).items()}}


def save_best_final_model(model, tokenizer, directory, score, run_dir):
    """Keep one evaluable final policy per Pod; this is not optimizer-resumable."""
    directory = Path(directory)
    metadata = directory/"checkpoint_metadata.json"
    if metadata.exists() and json.loads(metadata.read_text())["validation_pass1"] >= score:
        return None
    if shutil.disk_usage(directory.parent).free < 8*1024**3:
        return {"state":"skipped_low_disk_space"}
    candidate = directory.with_name(directory.name+".candidate")
    previous = directory.with_name(directory.name+".previous")
    if candidate.exists() or previous.exists():
        raise RuntimeError("Inspect an interrupted checkpoint save before replacing it.")
    model.save_pretrained(candidate,safe_serialization=True,max_shard_size="2GB")
    tokenizer.save_pretrained(candidate)
    dump(candidate/"checkpoint_metadata.json",{"validation_pass1":score,"run_dir":str(run_dir),
                                                "contains_optimizer_state":False})
    if directory.exists():directory.rename(previous)
    try:
        candidate.rename(directory)
    except BaseException:
        if previous.exists():previous.rename(directory)
        raise
    if previous.exists():shutil.rmtree(previous)
    return {"state":"saved","path":str(directory),"validation_pass1":score}


def run_offpolicy_training(model_id, prompt_name, train_path, val_path, sampling, training,
                           *, method, cliprange, seed, output_dir, experiment_config,
                           wandb_kwargs=None, final_samples=8):
    root = Path(output_dir)
    root.mkdir(parents=True,exist_ok=True)
    if (root/"metrics.jsonl").exists():
        raise RuntimeError("Existing metrics cannot be overwritten or resumed without optimizer state.")
    if method not in ("none","noclip","grpo","gspo"):
        raise ValueError("Unsupported off-policy method.")
    if training.algorithm != "grpo":
        raise ValueError("The controlled Section 6 matrix uses standard GRPO advantages and sequence normalization.")
    if training.train_batch_size % sampling.group_size or sampling.rollout_batch_size % training.train_batch_size:
        raise ValueError("Training minibatches must preserve complete groups.")
    if training.gradient_accumulation_steps < 1 or training.train_batch_size % training.gradient_accumulation_steps:
        raise ValueError("Microbatch size must be positive and divide the optimizer batch.")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    started = time.perf_counter()
    config = {"model_id":model_id,"system_prompt":prompt_name,"sampling":asdict(sampling),
              "training":asdict(training),"seed":seed,"validation_seed":0,
              "importance_reweighting_method":method,"cliprange":cliprange,
              "optimizer_updates_per_inference_batch":sampling.rollout_batch_size//training.train_batch_size,
              "microbatch_size":training.gradient_accumulation_steps,
              "accumulation_passes_per_update":training.train_batch_size//training.gradient_accumulation_steps,
              "gradient_accumulation_steps_semantics":"legacy_response_microbatch_size",
              "experiment":experiment_config,"final_diagnostic_samples":final_samples}
    dump(root/"run_config.json",config)
    prompt_text = (Path(__file__).parent/"prompts"/f"{prompt_name}.prompt").read_text()
    train_data = [json.loads(x) for x in Path(train_path).read_text().splitlines() if x.strip()]
    all_val = [json.loads(x) for x in Path(val_path).read_text().splitlines() if x.strip()]
    val_data = random.Random(0).sample(all_val,min(training.n_val_examples,len(all_val)))
    model,tokenizer = checkpoint.get_model_and_tokenizer(model_id,"cuda:0")
    optimizer = torch.optim.AdamW(model.parameters(),lr=training.learning_rate,
        betas=training.betas,eps=training.adamw_eps,weight_decay=training.weight_decay)
    params = {"temperature":sampling.sampling_temperature,"top_p":1.,"max_tokens":sampling.sampling_max_tokens,
              "n":sampling.group_size,"seed":seed}
    if prompt_name != "question_only":
        params.update(stop=["</answer>"],include_stop_str_in_output=True)
    reward_fn = drgrpo_grader.question_only_reward_fn if prompt_name == "question_only" else drgrpo_grader.r1_zero_reward_fn
    server = vllm_utils.VLLMServer(model_id=model_id,load_format="dummy",seed=seed)
    run = None
    updates = completed = 0
    validation = {}
    timing = {key:0. for key in ("generation","old_scoring","training","validation","final_diagnostic","checkpoint")}
    checkpoint_result = None
    state = "completed"
    try:
        server.start();server.init_weight_sync("cuda:0")
        run = wandb.init(config=config,**({"project":"cs336-assignment5",**(wandb_kwargs or {})}))
        def log(metrics,step):
            plain = json_value(metrics)
            with (root/"metrics.jsonl").open("a") as file:
                file.write(json.dumps({"_step":step,**plain},allow_nan=False)+"\n")
            run.log(plain,step=step)
        for iteration in range(training.num_rollout_steps):
            server.sync_policy_weights(model)
            selected = random.sample(train_data,sampling.num_prompts)
            prompts = [prompt_text.format(question=row["question"]) for row in selected]
            ground = [extract_answer_gsm8k(row["answer"]) for row in selected]
            before = time.perf_counter()
            completions = server.generate_completions(prompts,params)
            generation = time.perf_counter()-before
            if len(completions) != sampling.rollout_batch_size:
                raise RuntimeError("Incorrect rollout response count.")
            responses = [response.text for response in completions]
            repeated_prompts = [prompt for prompt in prompts for _ in range(sampling.group_size)]
            repeated_ground = [answer for answer in ground for _ in range(sampling.group_size)]
            def optimizer_log(metadata):
                nonlocal updates
                updates += 1
                policy = metadata["policy_gradient_loss_metadata"]
                row = {"inference_batch":iteration+1,"optimizer_update":updates,
                       "minibatch_offset":metadata["minibatch_offset"],"loss":metadata["loss"],
                       "grad_norm":metadata["grad_norm"],"clip_fraction":policy.get("clip_fraction"),
                       "ratio_outside_clip_fraction":policy.get("ratio_outside_clip_fraction"),
                       "elapsed_seconds":time.perf_counter()-started}
                with (root/"optimizer_metrics.jsonl").open("a") as file:
                    file.write(json.dumps(row,allow_nan=False)+"\n")
            before = time.perf_counter()
            metrics = train_rollout_batch(model,tokenizer,optimizer,repeated_prompts,responses,repeated_ground,
                sampling.group_size,training.train_batch_size,training.train_batch_size//training.gradient_accumulation_steps,
                training.max_grad_norm,reward_fn,method,cliprange,optimizer_log)
            training_seconds = time.perf_counter()-before
            timing["generation"] += generation
            timing["old_scoring"] += metrics["time/sampling_policy_scoring_seconds"]
            timing["training"] += training_seconds-metrics["time/sampling_policy_scoring_seconds"]
            completed = iteration+1
            metrics.update({"train/optimizer_updates_total":updates,"time/generation_seconds":generation,
                            "time/training_seconds":training_seconds,"time/elapsed_seconds":time.perf_counter()-started,
                            **{f"train/{k}":v for k,v in completion_statistics(completions,tokenizer).items()}})
            log(metrics,iteration)
            if iteration % training.steps_to_log_training_rollouts == 0 or completed == training.num_rollout_steps:
                dump(root/f"rollouts_step_{iteration:06d}.json",[
                    {"step":iteration,"prompt":selected[i//sampling.group_size]["question"],
                     "ground_truth":repeated_ground[i],"response":response,
                     "correct":bool(reward_fn(response,repeated_ground[i])["answer_reward"])}
                    for i,response in enumerate(responses)])
            if completed % training.steps_to_validation == 0 or completed == training.num_rollout_steps:
                before = time.perf_counter();server.sync_policy_weights(model)
                validation = perform_validation(server,val_data,prompt_text,params,reward_fn,
                    batch_size=training.validation_batch_size,tokenizer=tokenizer,validation_seed=0)
                timing["validation"] += time.perf_counter()-before
                log({**validation,"optimizer_updates":updates,"time/elapsed_seconds":time.perf_counter()-started},iteration)
                print(f"Validation after {completed} inference batches / {updates} optimizer updates: {validation}",flush=True)
        if final_samples:
            before = time.perf_counter()
            diagnostic = multisample_validation(server,val_data,prompt_text,params,reward_fn,tokenizer,
                root/"final_validation_8samples.json",n=final_samples)
            timing["final_diagnostic"] += time.perf_counter()-before
            log(diagnostic,training.num_rollout_steps)
            validation.update(diagnostic)
        destination = experiment_config.get("best_final_checkpoint_root")
        if destination:
            before = time.perf_counter()
            checkpoint_result = save_best_final_model(model,tokenizer,destination,validation["val/pass@1"],root)
            timing["checkpoint"] += time.perf_counter()-before
    except FloatingPointError as error:
        state = "diverged"
        dump(root/"divergence.json",{"error":str(error),"completed_inference_batches":completed,
                                     "optimizer_updates":updates,"elapsed_seconds":time.perf_counter()-started})
    finally:
        if run is not None: run.finish()
        server.stop()
    summary = {"state":state,"completed_inference_batches":completed,"completed_updates":completed,
               "optimizer_updates":updates,"wandb_run_id":getattr(run,"id",None),
               "wandb_url":getattr(run,"url",None),"wall_seconds":time.perf_counter()-started,
               "timing_seconds":timing,**validation}
    summary["checkpoint"] = checkpoint_result
    if state == "diverged":
        summary["last_validation_before_divergence"] = validation
        for key in list(summary):
            if key.startswith("val/"):del summary[key]
    dump(root/"summary.json",summary)
    return summary
