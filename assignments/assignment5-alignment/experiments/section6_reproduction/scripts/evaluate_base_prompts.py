#!/usr/bin/env python3
"""Section 3 base-model prompting, separate from RL prompt ablations."""
from collections import Counter
import json
from pathlib import Path
import random
import time
from transformers import AutoTokenizer

from cs336_alignment import checkpoint,drgrpo_grader,vllm_utils
from cs336_alignment.training_loop import extract_answer_gsm8k,completion_statistics
from cs336_alignment.section6_training import dump

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/prompt_baselines'


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():return
    dataset=[json.loads(x) for x in (ROOT/'data/gsm8k/test.jsonl').read_text().splitlines() if x]
    dataset=random.Random(0).sample(dataset,1024)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint.OLMO)
    server=vllm_utils.VLLMServer(model_id=checkpoint.OLMO,gpu=1,seed=0)
    summaries={}
    try:
        server.start()
        for name in ('question_only','r1_zero','r1_zero_three_shot_gsm8k'):
            text=(ROOT/'cs336_alignment/prompts'/f'{name}.prompt').read_text()
            params={'temperature':1.,'top_p':1.,'max_tokens':512,'n':1,'seed':0}
            if name!='question_only':params.update(stop=['</answer>'],include_stop_str_in_output=True)
            grader=drgrpo_grader.question_only_reward_fn if name=='question_only' else drgrpo_grader.r1_zero_reward_fn
            before=time.perf_counter()
            responses=server.generate_completions([text.format(question=x['question']) for x in dataset],params,batch_size=32)
            if len(responses)!=1024:raise RuntimeError('Expected one response for each fixed held-out question.')
            rows=[];categories=Counter();audit={}
            for item,response in zip(dataset,responses):
                answer=extract_answer_gsm8k(item['answer'])
                grade=grader(response.text,answer)
                category=f'format_{int(grade["format_reward"])}_correct_{int(grade["answer_reward"])}'
                categories[category]+=1
                row={'question':item['question'],'reference_solution':item['answer'],'ground_truth':answer,
                     'response':response.text,'grades':grade,'category':category,
                     'finish_reason':response.finish_reason,
                     'generated_tokens':len(response.token_ids) if response.token_ids else len(tokenizer.encode(response.text,add_special_tokens=False))}
                rows.append(row)
                if len(audit.setdefault(category,[]))<20:audit[category].append(row)
            summary={'model':checkpoint.OLMO,'prompt':name,'num_questions':1024,'decoding':params,
                'pass1':sum(r['grades']['answer_reward'] for r in rows)/1024,
                'format_reward':sum(r['grades']['format_reward'] for r in rows)/1024,
                'category_counts':dict(categories),'elapsed_seconds':time.perf_counter()-before,
                **completion_statistics(responses,tokenizer)}
            dump(OUT/f'{name}_responses.json',rows)
            dump(OUT/f'{name}_audit_examples.json',audit)
            dump(OUT/f'{name}_summary.json',summary)
            summaries[name]=summary
        dump(OUT/'summary.json',summaries)
    finally:server.stop()


if __name__=='__main__':main()
