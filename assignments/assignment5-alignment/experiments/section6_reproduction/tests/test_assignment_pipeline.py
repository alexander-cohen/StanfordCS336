import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import run_assignment_pipeline as pipeline
import run_grpo_experiments as queue


def records():
    return {spec.run_id: {"id": spec.run_id, "learning_rate": spec.learning_rate,
                         "seed": spec.seed,
                         "accuracy": {"2e-6": 0.01, "6e-6": 0.3, "1e-5": 0.42,
                                      "1.4e-5": 0.46, "1.8e-5": 0.44}[spec.learning_rate]}
            for spec in pipeline.sweep_plan()}


def test_confirmation_uses_baseline_and_best_other_rate_with_two_seeds_each():
    plan = pipeline.confirmation_plan(records())
    assert len(plan) == 4
    assert {s.learning_rate for s in plan} == {"1e-5", "1.4e-5"}
    for rate in {s.learning_rate for s in plan}:
        assert {s.seed for s in plan if s.learning_rate == rate} == {0, 1}
    incomplete = records()
    incomplete.pop(next(iter(incomplete)))
    with pytest.raises(ValueError, match="four seeds"):
        pipeline.confirmation_plan(incomplete)


def test_followups_are_24_unique_jobs_split_without_overlap():
    plan = pipeline.followup_plan("1e-5")
    protocol = {"run_plan": [vars(spec) for spec in plan]}
    assert len(plan) == len({s.run_id for s in plan}) == 24
    prompts = [s for s in plan if s.stage == "prompt"]
    algorithms = [s for s in plan if s.stage == "algorithm"]
    assert len(prompts) == 8 and len(algorithms) == 16
    assert {s.prompt for s in prompts} == {"question_only", "r1_zero_three_shot_gsm8k"}
    assert {s.algorithm for s in algorithms} == {"grpo_constant", "dr_grpo", "rft", "maxrl"}
    shards = [queue.selected_plan("all", i, 2, protocol) for i in range(2)]
    assert [len(s) for s in shards] == [12, 12]
    assert not ({s.run_id for s in shards[0]} & {s.run_id for s in shards[1]})


def test_fixed_lr_matrix_adds_fresh_matched_group_controls():
    plan = pipeline.fixed_lr_plan("1e-5")
    assert len(plan) == len({s.run_id for s in plan}) == 32
    assert {s.learning_rate for s in plan} == {"1e-5"}
    for group_size in (8, 16):
        controls = [s for s in plan if s.stage == "group" and s.group_size == group_size]
        assert {s.seed for s in controls} == {0, 1, 2, 3}
        assert all(s.prompt == "r1_zero" and s.algorithm == "grpo" for s in controls)
    protocol = {"run_plan": [vars(s) for s in plan]}
    shards = [queue.selected_plan("all", i, 2, protocol) for i in range(2)]
    assert [len(s) for s in shards] == [16, 16]
    assert set(shards[0]).isdisjoint(shards[1])
    assert set(shards[0]) | set(shards[1]) == set(plan)


def test_per_run_group_size_is_preserved_and_invalid_sizes_rejected(tmp_path):
    path = tmp_path / "plan.json"
    pipeline.freeze_plan(path, pipeline.fixed_lr_plan("1e-5"), 200, {})
    args = queue.parse_args(["plan", "--plan-file", str(path), "--microbatch-size", "4"])
    protocol = queue.make_protocol(args)
    assert protocol["rollout_batch_size"] == 256
    assert protocol["gradient_accumulation_steps"] == 64
    assert {s.group_size for s in queue.build_plan(protocol) if s.stage == "group"} == {8, 16}
    value = json.loads(path.read_text())
    value["runs"][0]["group_size"] = 15
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="group size"):
        queue.make_protocol(args)


def test_explicit_user_lr_starts_local_jobs_without_global_sweep_barrier(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    state = tmp_path / "state"
    monkeypatch.setattr(pipeline, "STATE", state)
    monkeypatch.setattr(pipeline, "check_cpu_stamp", lambda: None)
    monkeypatch.setattr(pipeline, "local_sweep_finished", lambda config: True)
    # This path must never consult W&B or wait for the other Pod's sweep.
    monkeypatch.setattr(pipeline, "poll_finished", Mock(side_effect=AssertionError("global barrier reached")))
    calls = []
    monkeypatch.setattr(pipeline, "gpu_preflight", lambda size: calls.append(("preflight", size)))
    monkeypatch.setattr(pipeline, "execute_plan", lambda *args: calls.append(("execute", args)))
    config = {"selected_learning_rate": "1e-5", "shard_index": 1, "microbatch_size": 4}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    pipeline.watch(path, interval=10)
    assert json.loads((state / "selected_lr.json").read_text()) == {"learning_rate": "1e-5"}
    plan = json.loads((state / "fixed_lr_followup_plan.json").read_text())
    assert len(plan["runs"]) == 32
    assert calls[0] == ("preflight", 4)
    assert calls[1][1][-2:] == (1, 4)
    assert json.loads((state / "status.json").read_text())["phase"] == "local_ablations_completed"


def test_manual_lr_gate_requires_results_and_never_overwrites_a_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "STATE", tmp_path)
    with pytest.raises(RuntimeError, match="not ready"):
        pipeline.choose_lr("1e-5")
    (tmp_path / "lr_comparison.json").write_text("{}")
    pipeline.choose_lr("1e-5")
    assert json.loads((tmp_path / "selected_lr.json").read_text()) == {"learning_rate": "1e-5"}
    with pytest.raises(RuntimeError, match="already selected"):
        pipeline.choose_lr("6e-6")


def test_custom_plan_roundtrip_preserves_horizon_and_algorithm(tmp_path):
    path = tmp_path / "plan.json"
    pipeline.freeze_plan(path, pipeline.followup_plan("6e-6"), 200, {"chosen_manually": True})
    args = queue.parse_args(["plan", "--plan-file", str(path)])
    protocol = queue.make_protocol(args)
    assert protocol["gradient_accumulation_steps"] == 256
    assert protocol["microbatch_size"] == 1
    assert protocol["updates"] == 200
    assert len(queue.build_plan(protocol)) == 24
    manifest = queue.ensure_manifest(tmp_path / "runs", protocol)
    assert len(manifest["runs"]) == 24


def test_duplicate_plan_and_nonfinite_learning_rate_are_rejected(tmp_path):
    path = tmp_path / "plan.json"
    plan = pipeline.followup_plan("1e-5")
    pipeline.freeze_plan(path, [plan[0], plan[0]], 200, {})
    args = queue.parse_args(["plan", "--plan-file", str(path)])
    with pytest.raises(ValueError, match="duplicate"):
        queue.make_protocol(args)
    path.unlink()
    pipeline.freeze_plan(path, pipeline.followup_plan("nan"), 200, {})
    with pytest.raises(ValueError, match="finite"):
        queue.make_protocol(args)


def fake_run(spec, protocol, state="finished", accuracy=0.4):
    return SimpleNamespace(
        id="wandb-" + spec.run_id, url="https://example.invalid/" + spec.run_id,
        state=state,
        config={"seed": spec.seed, "system_prompt": spec.prompt,
                "training": {"num_rollout_steps": 200, "learning_rate": float(spec.learning_rate),
                             "train_batch_size": 256},
                "sampling": {"group_size": 8, "sampling_max_tokens": 512, "sampling_temperature": 1.0},
                "experiment": {"run_id": spec.run_id, "source_sha256": protocol["source_sha256"],
                               "data_sha256": protocol["data_sha256"]}},
        summary={"_step": 199, "val/num_examples": 1024, "val/pass@1": accuracy},
    )


def test_wandb_barrier_refreshes_and_ignores_unfinished_runs():
    protocol = {"rollout_batch_size": 256, "group_size": 8, "max_tokens": 512,
                "temperature": 1.0, "validation_examples": 1024,
                "source_sha256": {"a": "source"}, "data_sha256": {"b": "data"}}
    plan = pipeline.sweep_plan()
    runs = [fake_run(spec, protocol) for spec in plan[:-1]] + [fake_run(plan[-1], protocol, "running")]
    api = SimpleNamespace(flush=Mock(), runs=Mock(return_value=runs))
    found = pipeline.collect_finished(api, "group", plan, 200, protocol)
    assert len(found) == 19
    api.flush.assert_called_once()
    runs[-1].state = "finished"
    assert len(pipeline.collect_finished(api, "group", plan, 200, protocol)) == 20
    runs[-1].config["training"]["num_rollout_steps"] = 100
    with pytest.raises(RuntimeError, match="frozen protocol"):
        pipeline.collect_finished(api, "group", plan, 200, protocol)


def test_gpu_preflight_is_not_scheduled_before_local_sweep_completion(tmp_path):
    config = {"sweep_output": str(tmp_path), "shard_index": 0}
    assert not pipeline.local_sweep_finished(config)
    for spec in queue.selected_plan("all", 0, 2):
        directory = tmp_path / spec.run_id
        directory.mkdir()
        (directory / "status.json").write_text('{"state":"completed"}')
        (directory / "summary.json").write_text('{"completed_updates":200}')
    assert pipeline.local_sweep_finished(config)
