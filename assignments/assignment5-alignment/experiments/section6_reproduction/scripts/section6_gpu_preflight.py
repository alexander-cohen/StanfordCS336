#!/usr/bin/env python3
"""Controlled nonzero-gradient A40 check; no experiment weights are reused."""
import json
from pathlib import Path
import time

import torch

from cs336_alignment import checkpoint,vllm_utils
from cs336_alignment.section6_training import train_rollout_batch,dump

ROOT=Path(__file__).resolve().parents[1]


def reward(response,answer):
    value=float(response.endswith('<answer>2</answer>'))
    return {'reward':value,'answer_reward':value,'format_reward':1.}


def main():
    if torch.cuda.device_count()!=2:raise RuntimeError('Two visible GPUs are required.')
    model,tokenizer=checkpoint.get_model_and_tokenizer(checkpoint.OLMO,'cuda:0')
    torch.cuda.reset_peak_memory_stats(0)
    server=vllm_utils.VLLMServer(model_id=checkpoint.OLMO,load_format='dummy',seed=0)
    results=[]
    try:
        server.start();server.init_weight_sync('cuda:0');server.sync_policy_weights(model)
        text=(ROOT/'cs336_alignment/prompts/r1_zero.prompt').read_text().format(question='What is 1+1?')
        generated=server.generate_completions([text],{'n':2,'max_tokens':16,'temperature':1.,'seed':0})
        if len(generated)!=2:raise RuntimeError('vLLM health/weight-sync generation failed.')
        prefix='<think> '+('We carefully add the values. '*110)+' </think> '
        responses=[prefix+'<answer>'+('2' if i%8<4 else '3')+'</answer>' for i in range(256)]
        longest=max(len(tokenizer.encode(r)) for r in responses)
        for label,epsilon in [('none',None),('noclip',None),('grpo',.2),('gspo',.0003),('onpolicy_control',None)]:
            method='none' if label=='onpolicy_control' else label
            train_batch=256 if label=='onpolicy_control' else 8
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,betas=(.9,.95),weight_decay=0.)
            before=time.perf_counter()
            stats=train_rollout_batch(model,tokenizer,optimizer,[text]*256,responses,['2']*256,
                8,train_batch,train_batch//4,1.,reward,method,epsilon)
            if stats['train/optimizer_updates_in_rollout_batch']!=256//train_batch or stats['train/grad_norm_max']<=0:
                raise RuntimeError('Preflight must exercise 32 optimizer updates and a nonzero policy gradient.')
            results.append({'method':label,'elapsed_seconds':time.perf_counter()-before,**stats})
            del optimizer
        dump(ROOT/'experiments/section6_pipeline/gpu_preflight.json',{
            'passed':True,'response_tokens':longest,'peak_allocated_gib':torch.cuda.max_memory_allocated(0)/1024**3,
            'gpu_names':[torch.cuda.get_device_name(i) for i in range(2)],'results':results})
    finally:server.stop()


if __name__=='__main__':main()
