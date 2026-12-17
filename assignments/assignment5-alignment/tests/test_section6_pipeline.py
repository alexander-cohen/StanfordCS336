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



def test_source_change_blocks_execution(monkeypatch):
    monkeypatch.setattr(pipeline,'snapshot',lambda:{'id':'changed'})
    with pytest.raises(RuntimeError,match='changed'):
        pipeline.verify({'id':'original'})


@pytest.mark.parametrize("batch_size,passes", [(8, 2), (256, 64)])
def test_worker_keeps_four_response_microbatches(monkeypatch,tmp_path,batch_size,passes):
    import json
    from cs336_alignment import section6_training
    captured = {}
    def run(*args, **kwargs):
        captured["training"] = args[5]
        captured["sampling"] = args[4]
    monkeypatch.setattr(pipeline, "verify", lambda expected: None)
    monkeypatch.setattr(section6_training, "run_offpolicy_training", run)
    config = {"snapshot": {}, "run_dir": str(tmp_path / "run"),
              "job": {"train_batch_size": batch_size, "method": "none",
                      "cliprange": None, "seed": 0, "run_id": "test", "variant": "test"}}
    path = tmp_path / "config.json";path.write_text(json.dumps(config))
    pipeline.worker(path)
    assert captured["training"].gradient_accumulation_steps == 4
    assert captured["training"].train_batch_size // captured["training"].gradient_accumulation_steps == passes
    assert captured["sampling"].rollout_batch_size == 256
