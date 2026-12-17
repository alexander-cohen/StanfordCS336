#!/usr/bin/env python3
"""Independent per-Pod Section 6 queues; every job starts from the base model."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'experiments/section6_200'
STATE=ROOT/'experiments/section6_pipeline'
MODEL='allenai/OLMo-2-0425-1B'
METHODS={'naive':('none',None),'noclip':('noclip',None),'clip':('grpo',.2),'gspo':('gspo',.0003)}


class QueueAlreadyRunning(RuntimeError):pass


def now():return datetime.now(timezone.utc).isoformat()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');temporary.replace(path)


def plan():
    offpolicy=[{'variant':variant,'method':method,'cliprange':epsilon,'seed':seed,'train_batch_size':8,
             'run_id':f'offpolicy_{variant}_lr1e-5_seed{seed}'}
            for variant,(method,epsilon) in METHODS.items() for seed in range(4)]
    controls=[{'variant':'onpolicy_control','method':'none','cliprange':None,'seed':seed,'train_batch_size':256,
               'run_id':f'onpolicy_control_lr1e-5_seed{seed}'} for seed in range(4)]
    return offpolicy+controls


def snapshot():
    paths=list((ROOT/'cs336_alignment').glob('*.py'))+list((ROOT/'cs336_alignment/prompts').glob('*.prompt'))
    paths += [ROOT/'scripts'/name for name in ('section6_pipeline.py','section6_gpu_preflight.py','evaluate_base_prompts.py')]
    paths += [ROOT/'tests'/name for name in ('test_grpo.py','adapters.py','test_on_policy_variants.py','test_offpolicy_invariants.py','test_offpolicy_loop.py','test_section6_pipeline.py')]
    paths += [ROOT/name for name in ('pyproject.toml','uv.lock','data/gsm8k/train.jsonl','data/gsm8k/test.jsonl')]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths) if not p.name.startswith('._')}
    return {'id':hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),'sha256':hashes}


def verify(expected):
    if snapshot()!=expected:raise RuntimeError('Section 6 source or data changed after validation.')


def environment(cpu=False):
    env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None)
    env.update(PYTHONPATH=str(ROOT),NCCL_P2P_DISABLE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
    if cpu:env.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1')
    return env


def cpu_checks(source):
    command=[sys.executable,'-m','pytest','tests/test_grpo.py','tests/test_on_policy_variants.py',
             'tests/test_offpolicy_invariants.py','tests/test_offpolicy_loop.py','tests/test_section6_pipeline.py',
             'tests/test_validation.py','tests/test_experiment_metrics.py','-q']
    with (STATE/'cpu_checks.log').open('w') as log:
        result=subprocess.run(command,cwd=ROOT,env=environment(cpu=True),stdout=log,stderr=subprocess.STDOUT)
    write(STATE/'cpu_checks.json',{'returncode':result.returncode,'source_snapshot':source['id'],'command':command,'finished_at':now()})
    if result.returncode:raise RuntimeError('CPU checks failed; inspect cpu_checks.log before GPU work.')
    verify(source)


def current_shard_states(shard):
    from run_grpo_experiments import RunSpec
    base=Path('/workspace/cs336-next/experiments')
    specs=read(base/'assignment_pipeline/fixed_lr_followup_plan.json')['runs']
    states=[]
    for index,item in enumerate(specs):
        if index%2!=shard:continue
        path=base/'ablations_lr1e-5_200'/RunSpec(**item).run_id/'status.json'
        states.append(read(path).get('state') if path.exists() else 'pending')
    if len(states)!=16:raise RuntimeError('The preserved on-policy shard must contain sixteen jobs.')
    return states


def wait_current(shard,source):
    while True:
        states=current_shard_states(shard)
        if any(s=='failed' for s in states):raise RuntimeError('Existing on-policy queue failed; preserve it and diagnose first.')
        ready=all(s=='completed' for s in states)
        if ready:
            try:
                with socket.create_connection(('127.0.0.1',8000),timeout=1):ready=False
            except OSError:pass
        if ready:return
        write(STATE/'status.json',{'phase':'waiting_for_own_onpolicy_shard','shard':shard,
            'onpolicy_completed':states.count('completed'),'expected_onpolicy_runs':16,'source_snapshot':source['id'],'updated_at':now()})
        time.sleep(30)


def worker(config_file):
    config=read(config_file);verify(config['snapshot'])
    from cs336_alignment.training_loop import SamplingHyperparameters,TrainingHyperparameters
    from cs336_alignment.section6_training import run_offpolicy_training
    sampling=SamplingHyperparameters(rollout_batch_size=256,group_size=8,sampling_temperature=1.,sampling_max_tokens=512)
    item=config['job']
    training=TrainingHyperparameters(num_rollout_steps=200,learning_rate=1e-5,train_batch_size=item['train_batch_size'],
        gradient_accumulation_steps=item['train_batch_size']//4,algorithm='grpo',steps_to_validation=10,n_val_examples=1024,
        validation_batch_size=32,steps_to_log_training_rollouts=40)
    run_offpolicy_training(MODEL,'r1_zero',ROOT/'data/gsm8k/train.jsonl',ROOT/'data/gsm8k/test.jsonl',
        sampling,training,method=item['method'],cliprange=item['cliprange'],seed=item['seed'],
        output_dir=config['run_dir'],experiment_config={'snapshot':config['snapshot'],'job':item,
            'best_final_checkpoint_root':str(OUTPUT/'best_final_policy')},
        wandb_kwargs={'project':'cs336-assignment5','entity':'ac6074-new-york-university',
            'group':'grpo_section6_lr1e5_200_v1','name':item['run_id'],'job_type':'onpolicy_control' if item['train_batch_size']==256 else 'offpolicy',
            'tags':['section6',item['variant'],f'seed:{item["seed"]}']},final_samples=8)


def run_pipeline(shard):
    STATE.mkdir(parents=True,exist_ok=True);OUTPUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.section6_pipeline.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise QueueAlreadyRunning('A Section 6 queue already owns this Pod.') from error
        source=snapshot()
        manifest={'protocol':{'model':MODEL,'lr':1e-5,'inference_batches':200,'responses_per_batch':256,
            'group_size':8,'train_batch_size':8,'microbatch_size':4,'accumulation_steps':2,
            'optimizer_updates_per_inference_batch':{'offpolicy':32,'onpolicy_control':1},'validation_examples':1024,'validation_interval':10,
            'offpolicy_runs':16,'matched_onpolicy_controls':4,'log_probability_precision':'float32',
            'temperature':1.,'max_tokens':512,'prompt':'r1_zero','final_heldout_samples':8},
            'snapshot':source,'runs':plan()}
        if (OUTPUT/'manifest.json').exists() and read(OUTPUT/'manifest.json')!=manifest:
            raise RuntimeError('Existing experiment manifest differs; do not overwrite earlier results.')
        write(OUTPUT/'manifest.json',manifest)
        jobs=[item for index,item in enumerate(plan()) if index%2==shard]
        terminal=lambda item:(OUTPUT/item['run_id']/'status.json').exists() and read(OUTPUT/item['run_id']/'status.json').get('state') in ('completed','diverged')
        if all(terminal(item) for item in jobs) and (shard==0 or (ROOT/'experiments/prompt_baselines/summary.json').exists()):
            write(STATE/'status.json',{'phase':'completed_local_section6_shard','shard':shard,'terminal_jobs':len(jobs),'updated_at':now()})
            return
        cpu_checks(source)
        wait_current(shard,source)
        verify(source)
        write(STATE/'status.json',{'phase':'gpu_preflight','shard':shard,'updated_at':now()})
        with (STATE/'gpu_preflight.log').open('w') as log:
            result=subprocess.run([sys.executable,str(ROOT/'scripts/section6_gpu_preflight.py')],
                cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT)
        if result.returncode or not read(STATE/'gpu_preflight.json').get('passed'):
            raise RuntimeError('GPU preflight failed; experiment queue remains stopped.')
        write(STATE/'gpu_preflight_source.json',{'source_snapshot':source['id'],'finished_at':now()})
        if shard==1:
            write(STATE/'status.json',{'phase':'base_prompt_evaluations','shard':shard,'updated_at':now()})
            with (STATE/'base_prompt_evaluations.log').open('w') as log:
                result=subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_base_prompts.py')],
                    cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError('Base prompt evaluations failed; inspect their log.')
        for item in jobs:
            verify(source)
            directory=OUTPUT/item['run_id'];status_file=directory/'status.json'
            if status_file.exists() and read(status_file).get('state') in ('completed','diverged'):
                continue
            if directory.exists():raise RuntimeError(f'Incomplete prior attempt at {directory}; inspect before retry.')
            directory.mkdir()
            config={'job':item,'run_dir':str(directory),'snapshot':source}
            write(directory/'config.json',config)
            status={'state':'running','started_at':now(),'source_snapshot':source['id']}
            write(status_file,status)
            write(STATE/'status.json',{'phase':'running_section6','shard':shard,'active_job':item['run_id'],'updated_at':now()})
            env=environment();env['PYTHONHASHSEED']=str(item['seed'])
            with (directory/'stdout.log').open('w') as log:
                child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_worker',str(directory/'config.json')],
                    cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write(status_file,{**status,'pid':child.pid})
                code=child.wait()
            summary=read(directory/'summary.json') if (directory/'summary.json').exists() else {}
            state=summary.get('state','failed') if code==0 else 'failed'
            expected_updates=200*(256//item['train_batch_size'])
            if state=='completed' and (summary.get('completed_inference_batches')!=200 or summary.get('optimizer_updates')!=expected_updates):
                state='failed'
            write(status_file,{**status,'state':state,'returncode':code,'finished_at':now()})
            if state not in ('completed','diverged'):raise RuntimeError(f'{item["run_id"]} failed; inspect stdout before retry.')
        write(STATE/'status.json',{'phase':'completed_local_section6_shard','shard':shard,'terminal_jobs':len(jobs),'updated_at':now()})


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_worker':worker(sys.argv[2])
    else:
        parser=argparse.ArgumentParser();parser.add_argument('--shard-index',type=int,choices=[0,1],required=True)
        args=parser.parse_args()
        try:run_pipeline(args.shard_index)
        except QueueAlreadyRunning:
            print('A Section 6 pipeline is already active; left unchanged.',flush=True)
        except BaseException as error:
            STATE.mkdir(parents=True,exist_ok=True)
            write(STATE/'status.json',{'phase':'failed','error_type':type(error).__name__,'error':str(error),'updated_at':now()})
            raise
