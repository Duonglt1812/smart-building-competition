"""Scoring, restart, and v2.1 configuration regression tests."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip(
    "optuna", reason="Install optimization/requirements.txt for Optuna tests"
)

from optimization import optuna_search, simulator_eval
from optimization.optuna_search import run_study, score_results, search_specs
from optimization.simulator_eval import QUICK_8, ScenarioResult
from smart_buildings.baselines.g36_components import PolicyConfig


@pytest.fixture(autouse=True)
def fixed_provenance(monkeypatch):
    monkeypatch.setattr(
        optuna_search, "_git_provenance", lambda: {"commit": "test-commit"}
    )


def _study(output: Path) -> dict:
    return json.loads((output / "study.json").read_text(encoding="utf-8"))


def _evaluate(config, scenario_ids, steps):
    return {
        key: ScenarioResult(-config.margin_heat_k * steps, steps, 0.1)
        for key in scenario_ids
    }


def test_fractional_cvar_uses_worst_twenty_percent():
    ids = tuple(str(i) for i in range(8))
    rows = {key: ScenarioResult(-10 * int(key), 10, 0.0) for key in ids}
    metrics = score_results(rows, ids, 10)
    assert metrics["mean_loss"] == 3.5
    assert metrics["cvar_20"] == pytest.approx((7 + 0.6 * 6) / 1.6)
    assert metrics["value"] == pytest.approx(3.5 + 0.25 * metrics["cvar_20"])


def test_search_bounds_and_quick8_use_v21_sources():
    specs = {spec.name: spec for spec in search_specs()}
    missing = {spec.name for spec in PolicyConfig.optuna_specs()} - specs.keys()
    assert missing == {
        "rls_forget_lambda",
        "ramp_safety_factor",
        "reheat_expand_thresh",
    }
    assert {spec.name for spec in specs.values() if spec.kind == "int"} == {
        "holiday_grace_min",
        "coast_window_min",
    }
    assert len(set(QUICK_8)) == 8
    assert set(QUICK_8) <= simulator_eval.train_scenarios()
    assert len({item.split("/")[1].rsplit("_", 1)[0] for item in QUICK_8}) == 5


def test_simulator_worker_passes_config_to_transfer_policy(monkeypatch):
    from smart_buildings import evaluate
    from smart_buildings.baselines import transfer_policy

    config = PolicyConfig(margin_heat_k=0.55)
    config_dir = simulator_eval.TRAIN_ROOT / QUICK_8[0]
    action_spec = object()
    policy = object()
    closed = []
    env = SimpleNamespace(
        action_spec=lambda: action_spec, close=lambda: closed.append(True)
    )

    def load_environment(path):
        assert path == config_dir / "config.gin"
        return env

    def make_policy(metadata, spec, *, config):
        assert metadata == {"scenario": config_dir}
        assert spec is action_spec
        assert config.margin_heat_k == 0.55
        return policy

    def run(env, tracker, actual_policy, steps):
        assert actual_policy is policy
        assert tracker is env
        assert env.metrics_path is None
        assert env._occupancy_normalization_constant == 125.0
        assert steps == 10
        return {"total_reward": -0.2, "num_steps": 10}

    monkeypatch.setattr(evaluate, "load_hybrid_environment", load_environment)
    monkeypatch.setattr(
        evaluate, "create_building_meta_data", lambda env, path: {"scenario": path}
    )
    monkeypatch.setattr(
        evaluate, "SimulationTracker", lambda env, capture_snapshots: env
    )
    monkeypatch.setattr(evaluate, "run_policy", run)
    monkeypatch.setattr(transfer_policy, "TransferPolicy", make_policy)
    result = simulator_eval._run_scenario(QUICK_8[0], config, 10)
    assert (result.total_reward, result.total_steps) == (-0.2, 10)
    assert closed == [True]


def test_resumes_to_total_and_reproduces_uninterrupted_candidates(tmp_path):
    calls = []

    def evaluator(config, scenario_ids, steps):
        calls.append(config)
        return _evaluate(config, scenario_ids, steps)

    resumed = tmp_path / "resumed"
    run_study(evaluator, resumed, ("test/scenario",), steps=10, trials=2, seed=42)
    run_study(evaluator, resumed, ("test/scenario",), steps=10, trials=5, seed=42)
    run_study(evaluator, resumed, ("test/scenario",), steps=10, trials=5, seed=42)
    assert len(calls) == 5
    assert calls[0] == PolicyConfig()
    for config in calls:
        assert type(config.holiday_grace_min) is int
        assert config.rls_forget_lambda == PolicyConfig().rls_forget_lambda
        assert config.reheat_expand_thresh == PolicyConfig().reheat_expand_thresh
        config.validate_optuna_bounds()

    continuous = tmp_path / "continuous"
    run_study(_evaluate, continuous, ("test/scenario",), steps=10, trials=5, seed=42)
    resumed_trials = _study(resumed)["trials"]
    continuous_trials = _study(continuous)["trials"]
    assert [trial["params"] for trial in resumed_trials] == [
        trial["params"] for trial in continuous_trials
    ]
    assert all(trial["state"] == "COMPLETE" for trial in resumed_trials)
    assert (resumed / "study.sqlite3").is_file()
    best = _study(resumed)["best_trial"]
    best_config = json.loads((resumed / "best_config.json").read_text(encoding="utf-8"))
    assert best_config == resumed_trials[best]["config"]

    with pytest.raises(ValueError, match="settings differ"):
        run_study(evaluator, resumed, ("test/scenario",), steps=20, trials=5, seed=42)


def test_failed_trial_kept_out_of_results_and_baseline_can_retry(tmp_path):
    def shortened(config, scenario_ids, steps):
        return {"test/scenario": ScenarioResult(-0.1, steps - 1, 0.1)}

    with pytest.raises(ValueError, match="expected 10 steps, got 9"):
        run_study(shortened, tmp_path, ("test/scenario",), steps=10, trials=1)
    assert _study(tmp_path)["trials"][0]["state"] == "FAIL"
    assert not (tmp_path / "best_config.json").exists()

    run_study(_evaluate, tmp_path, ("test/scenario",), steps=10, trials=1)
    failed, baseline = _study(tmp_path)["trials"]
    assert failed["state"] == "FAIL"
    assert baseline["state"] == "COMPLETE"
    assert baseline["config"] == PolicyConfig().to_dict()


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"wrong/scenario": ScenarioResult(-1.0, 10, 0.0)},
        {"test/scenario": ScenarioResult(float("nan"), 10, 0.0)},
    ],
)
def test_invalid_evaluation_data_cannot_be_scored(result):
    with pytest.raises(ValueError):
        score_results(result, ("test/scenario",), 10)
