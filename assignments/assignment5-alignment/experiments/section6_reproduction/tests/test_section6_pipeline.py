import importlib.util
from pathlib import Path

import pytest

spec=importlib.util.spec_from_file_location('section6_pipeline',Path(__file__).resolve().parents[1]/'scripts/section6_pipeline.py')
pipeline=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def test_two_nonoverlapping_ten_run_shards_cover_all_methods_and_matched_controls():
    plan=pipeline.plan()
    assert len(plan)==20 and len({x['run_id'] for x in plan})==20
    first={x['run_id'] for i,x in enumerate(plan) if i%2==0}
    second={x['run_id'] for i,x in enumerate(plan) if i%2==1}
    assert len(first)==len(second)==10 and not first&second
    for variant in pipeline.METHODS:
        assert {x['seed'] for x in plan if x['variant']==variant}=={0,1,2,3}
    assert {x['seed'] for x in plan if x['variant']=='onpolicy_control'}=={0,1,2,3}
    assert sum(x['train_batch_size']==8 for x in plan)==16


def test_ready_shard_does_not_wait_for_other_pod(monkeypatch):
    queried=[]
    def states(shard):
        queried.append(shard)
        return ['completed']*16
    monkeypatch.setattr(pipeline,'current_shard_states',states)
    monkeypatch.setattr(pipeline.socket,'create_connection',lambda *a,**k:(_ for _ in ()).throw(ConnectionRefusedError()))
    pipeline.wait_current(1,{'id':'example'})
    assert queried==[1]


def test_source_change_blocks_execution(monkeypatch):
    monkeypatch.setattr(pipeline,'snapshot',lambda:{'id':'changed'})
    with pytest.raises(RuntimeError,match='changed'):
        pipeline.verify({'id':'original'})
