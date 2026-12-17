import contextlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest


spec = importlib.util.spec_from_file_location(
    "cs336_experiment_runner", Path(__file__).resolve().parents[1] / "scripts/run_grpo_experiments.py"
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


def test_matrix_has_four_seeds_per_rate_and_reuses_baseline():
    plan = runner.build_plan()
    assert len(plan) == len({x.run_id for x in plan}) == 20
    assert all(x.stage == "baseline" and x.learning_rate == "1e-5" for x in plan[:4])
    for rate in runner.LEARNING_RATES:
        assert {x.seed for x in plan if x.learning_rate == rate} == {0, 1, 2, 3}
    assert len(runner.selected_plan("baseline")) == 4
    assert len(runner.selected_plan("sweep")) == 16


def test_default_protocol_has_requested_horizon_and_validation():
    args = runner.parse_args(["plan"])
    assert args.updates == 200
    assert args.eval_every == 10
    assert args.val_examples == 1024
    assert args.rollout_batch_size == 256


def test_four_pod_shards_partition_the_plan_without_duplicates():
    shards = [runner.selected_plan("all", index, 4) for index in range(4)]
    assert all(len(shard) == 5 for shard in shards)
    assert all(shard[0].stage == "baseline" for shard in shards)
    ids = [spec.run_id for shard in shards for spec in shard]
    assert len(ids) == len(set(ids)) == 20
    assert set(ids) == {spec.run_id for spec in runner.build_plan()}


def test_manifest_refuses_to_mix_experiment_procedures(tmp_path):
    protocol = {"updates": 200, "max_tokens": 512}
    original = runner.ensure_manifest(tmp_path, protocol)
    assert runner.ensure_manifest(tmp_path, protocol) == original
    with pytest.raises(RuntimeError, match="manifest differs"):
        runner.ensure_manifest(tmp_path, {**protocol, "updates": 100})


def test_summary_uses_final_accuracies_and_sample_variance(tmp_path):
    runner.ensure_manifest(tmp_path, {"updates": 200})
    for seed, accuracy in enumerate([0.2, 0.4, 0.6, 0.8]):
        directory = tmp_path / runner.RunSpec("baseline", "1e-5", seed).run_id
        directory.mkdir()
        runner.write_json(directory / "status.json", {"state": "completed"})
        runner.write_json(directory / "summary.json", {
            "completed_updates": 200, "val/pass@1": accuracy,
        })
    runner.summarize(tmp_path)
    aggregate = runner.read_json(tmp_path / "aggregate.json")
    baseline = next(x for x in aggregate if x["learning_rate"] == "1e-5")
    assert baseline["completed_runs"] == 4
    assert baseline["final_val_accuracy_mean"] == pytest.approx(0.5)
    assert baseline["final_val_accuracy_std"] == pytest.approx((0.2 / 3) ** 0.5)
    assert (tmp_path / "results.csv").exists()


def test_queue_refuses_active_training_without_wait(monkeypatch):
    monkeypatch.setattr(runner, "busy_reason", lambda: "training process PID 123 is already running")
    with pytest.raises(RuntimeError, match="already running"):
        runner.wait_until_idle(False)


def test_completed_baseline_is_skipped_without_starting_workers(tmp_path, monkeypatch):
    protocol = {"updates": 200}
    runner.ensure_manifest(tmp_path, protocol)
    for item in runner.selected_plan("baseline"):
        directory = tmp_path / item.run_id
        directory.mkdir()
        runner.write_json(directory / "status.json", {"state": "completed"})
        runner.write_json(directory / "summary.json", {"completed_updates": 200, "val/pass@1": 0.3})
    monkeypatch.setattr(runner, "make_protocol", lambda args: protocol)
    monkeypatch.setattr(runner, "verify_inputs", lambda protocol: None)
    monkeypatch.setattr(runner, "queue_lock", contextlib.nullcontext)
    launch = Mock()
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    runner.execute(runner.parse_args(["run", "--stage", "baseline", "--output-dir", str(tmp_path)]))
    launch.assert_not_called()


def test_failed_run_stops_the_queue_and_records_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "make_protocol", lambda args: {"updates": 200})
    monkeypatch.setattr(runner, "verify_inputs", lambda protocol: None)
    monkeypatch.setattr(runner, "queue_lock", contextlib.nullcontext)
    monkeypatch.setattr(runner, "wait_until_idle", lambda wait: None)
    child = Mock(pid=123)
    child.wait.return_value = 1
    launch = Mock(return_value=child)
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    args = runner.parse_args(["run", "--output-dir", str(tmp_path)])
    with pytest.raises(RuntimeError, match="failed"):
        runner.execute(args)
    assert launch.call_count == 1
    first = runner.build_plan()[0]
    assert runner.read_json(tmp_path / first.run_id / "status.json")["state"] == "failed"
    assert not (tmp_path / runner.build_plan()[1].run_id).exists()


def test_worker_overrides_changed_default_lr_and_passes_seeds(tmp_path, monkeypatch):
    import torch
    from cs336_alignment import training_loop
    monkeypatch.setattr(runner, "verify_inputs", lambda protocol: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runner.signal, "signal", Mock())
    train = Mock()
    monkeypatch.setattr(training_loop, "run_training_loop", train)
    protocol = {
        "updates": 200, "rollout_batch_size": 256, "temperature": 1.0,
        "max_tokens": 512, "validation_interval": 10, "validation_examples": 1024,
        "validation_batch_size": 32, "log_rollouts_every": 40, "validation_seed": 0,
        "wandb_project": "cs336-assignment5", "source_sha256": {}, "data_sha256": {},
    }
    path = tmp_path / "config.json"
    runner.write_json(path, {
        "protocol": protocol, "learning_rate": "1e-5", "seed": 2,
        "stage": "baseline", "run_id": "test", "run_dir": str(tmp_path / "run"),
        "wandb_group": "group",
    })
    runner.run_worker(path)
    training = train.call_args.args[5]
    assert training.learning_rate == 1e-5
    assert training.num_rollout_steps == 200
    assert train.call_args.kwargs["seed"] == 2
    assert train.call_args.kwargs["validation_seed"] == 0
