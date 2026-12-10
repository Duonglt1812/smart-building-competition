"""Scoring, restart, and v2.3 configuration regression tests."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

optuna = pytest.importorskip(
    "optuna", reason="Install optimization/requirements.txt for Optuna tests"
)

from optimization import artifacts, optuna_search, results, simulator_eval, validate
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


def test_search_bounds_and_quick8_match_v23_controller():
    excluded = {"damper_full_k", "reheat_expand_thresh", "rls_forget_lambda", "lunch_relax_k"}
    specs = search_specs()
    assert specs == tuple(
        spec for spec in PolicyConfig.optuna_specs() if spec.name not in excluded
    )
    assert len(specs) == 16
    assert "ramp_safety_factor" in {spec.name for spec in specs}
    assert {spec.name for spec in specs if spec.kind == "int"} == {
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
    actions = []
    policy = SimpleNamespace(get_action=lambda obs: actions.append(obs) or {
        "discrete_action": np.array([1], dtype=np.int32),
        "continuous_action": np.array([0], dtype=np.float32),
    })
    closed = []
    env = SimpleNamespace(
        action_spec=lambda: action_spec, close=lambda: closed.append(True),
        step=lambda action: (None, -0.02, False, False, {}),
        reward_components=[{"normalized_productivity_regret": -0.01}],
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
        assert tracker is env
        tracker.step(actual_policy("observation"))
        assert actions == ["observation"]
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
    policy.get_action = lambda obs: {"discrete_action": [float("inf")], "continuous_action": [0]}
    with pytest.raises(ValueError, match="invalid discrete action"):
        simulator_eval._run_scenario(QUICK_8[0], config, 10)
    assert closed == [True, True]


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
        assert type(config.coast_window_min) is int
        assert config.damper_full_k == PolicyConfig().damper_full_k
        assert config.lunch_relax_k == PolicyConfig().lunch_relax_k
        assert config.reheat_expand_thresh == PolicyConfig().reheat_expand_thresh
        assert config.coast_window_min % 5 == 0
        assert config.holiday_grace_min % 5 == 0
        config.validate_optuna_bounds()

    continuous = tmp_path / "continuous"
    run_study(_evaluate, continuous, ("test/scenario",), steps=10, trials=5, seed=42)
    resumed_trials = _study(resumed)["trials"]
    continuous_trials = _study(continuous)["trials"]
    assert [trial["params"] for trial in resumed_trials] == [
        trial["params"] for trial in continuous_trials
    ]
    assert all(
        getattr(config, name) == value
        for trial, config in zip(resumed_trials, calls, strict=True)
        for name, value in trial["params"].items()
    )
    assert any(
        config.ramp_safety_factor != calls[0].ramp_safety_factor for config in calls
    )
    assert all(trial["state"] == "COMPLETE" for trial in resumed_trials)
    assert (resumed / "study.sqlite3").is_file()
    best = _study(resumed)["best_trial"]
    best_config = json.loads((resumed / "best_config.json").read_text(encoding="utf-8"))
    assert best_config == resumed_trials[best]["config"]

    with pytest.raises(ValueError, match="settings differ"):
        run_study(evaluator, resumed, ("test/scenario",), steps=20, trials=5, seed=42)


def test_rejects_legacy_study_in_same_output_directory(tmp_path):
    storage = f"sqlite:///{(tmp_path / 'study.sqlite3').as_posix()}"
    legacy = optuna.create_study(study_name="transfer-v21", storage=storage)
    legacy.optimize(lambda trial: 1.0, n_trials=1)
    historical_export = tmp_path / "study.json"
    historical_export.write_text('{"study_name": "transfer-v21"}', encoding="utf-8")

    with pytest.raises(ValueError, match="contains another study"):
        run_study(_evaluate, tmp_path, ("test/scenario",), steps=10, trials=1)

    assert optuna.study.get_all_study_names(storage) == ["transfer-v21"]
    assert _study(tmp_path) == {"study_name": "transfer-v21"}
    assert legacy.best_value == 1.0


def test_failed_trial_kept_out_of_results_and_baseline_can_retry(tmp_path):
    def shortened(config, scenario_ids, steps):
        return {"test/scenario": ScenarioResult(-0.1, steps - 1, 0.1)}

    with pytest.raises(RuntimeError, match="expected 10 steps, got 9"):
        run_study(shortened, tmp_path, ("test/scenario",), steps=10, trials=1, max_failures=2)
    assert _study(tmp_path)["trials"][0]["state"] == "FAIL"
    assert not (tmp_path / "best_config.json").exists()

    run_study(_evaluate, tmp_path, ("test/scenario",), steps=10, trials=1)
    failed, failed_again, baseline = _study(tmp_path)["trials"]
    assert failed["state"] == failed_again["state"] == "FAIL"
    assert "ValueError" in failed["traceback"]
    assert baseline["state"] == "COMPLETE"
    assert baseline["config"] == PolicyConfig().to_dict()


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"wrong/scenario": ScenarioResult(-1.0, 10, 0.0)},
        {"test/scenario": ScenarioResult(float("nan"), 10, 0.0)},
        {"test/scenario": ScenarioResult(float("inf"), 10, 0.0)},
        {"test/scenario": ScenarioResult(-0.1, 10, float("inf"))},
    ],
)
def test_invalid_evaluation_data_cannot_be_scored(result):
    with pytest.raises(ValueError):
        score_results(result, ("test/scenario",), 10)

def test_strict_config_serialization_and_schema():
    config = PolicyConfig()
    payload = json.loads(json.dumps(config.to_dict()))
    assert optuna_search.load_config(payload) == config
    specs = config.optuna_specs()
    assert len(specs) == 20
    assert len({row.group for row in specs}) == 16
    assert len(payload) == 24
    for change in (
        {"extra": 42},
        {"holiday_grace_min": 36.0},
        {"ramp_safety_factor": 2.0},
        {"ramp_safety_factor": float("nan")},
        {"margin_heat_k": True},
    ):
        with pytest.raises(ValueError):
            optuna_search.load_config({**payload, **change})


def test_scenario_manifest_hashes_seeds_and_train_only():
    folders = simulator_eval.training_folders(QUICK_8)
    assert len({key.split("/")[0] for key in folders}) == 6
    manifest = simulator_eval.scenario_manifest(folders)
    assert [row["scenario_id"] for row in manifest] == list(QUICK_8)
    assert all(row["simulator_seeds"]["occupancy"] == 17321 for row in manifest)
    assert all("weather_csv" in row["files_sha256"] for row in manifest)
    with pytest.raises(ValueError, match="Unknown IDs"):
        simulator_eval.training_folders(("building_0601/minneapolis_1",))


def test_resume_rejects_seed_code_manifest_and_other_launcher(tmp_path, monkeypatch):
    run_study(_evaluate, tmp_path, ("test/scenario",), steps=10, trials=1)
    previous = _study(tmp_path)
    with pytest.raises(ValueError, match="settings differ"):
        run_study(_evaluate, tmp_path, ("test/scenario",), steps=10, trials=1, seed=43)
    with pytest.raises(ValueError, match="settings differ"):
        run_study(_evaluate, tmp_path, ("test/another",), steps=10, trials=1)

    with sqlite3.connect(tmp_path / "launcher.sqlite3") as lock:
        lock.execute("BEGIN EXCLUSIVE")
        with pytest.raises(RuntimeError, match="Could not lock"):
            run_study(_evaluate, tmp_path, ("test/scenario",), steps=10, trials=1)

    monkeypatch.setattr(optuna_search, "_git_provenance", lambda: {"commit": "other"})
    with pytest.raises(ValueError, match="settings differ"):
        run_study(_evaluate, tmp_path, ("test/scenario",), steps=10, trials=1)
    assert _study(tmp_path) == previous


def test_resumes_stale_running_with_and_without_saved_results(tmp_path):
    ids = ("test/scenario",)
    run_study(_evaluate, tmp_path, ids, steps=10, trials=1)
    with artifacts.study_storage(tmp_path) as storage:
        study = optuna.load_study(study_name="transfer-v23-tpe", storage=storage)
        stale = study.ask()
        stored = study.ask()
        stored_config = PolicyConfig(margin_heat_k=0.5)
        stored.set_user_attr("config", stored_config.to_dict())
        stored.set_user_attr("metrics", score_results(_evaluate(stored_config, ids, 10), ids, 10))
    run_study(_evaluate, tmp_path, ids, steps=10, trials=2)
    _, failed, recovered = _study(tmp_path)["trials"]
    assert (failed["number"], failed["state"]) == (stale.number, "FAIL")
    assert "Launcher stopped" in failed["error"]
    assert (recovered["number"], recovered["state"]) == (stored.number, "COMPLETE")
    assert recovered["config"] == stored_config.to_dict()


def test_cma_joint_sampling_and_resume_across_generation(tmp_path):
    ids = ("test/scenario",)
    tpe, cma, uninterrupted = [tmp_path / name for name in ("tpe", "cma", "full")]
    run_study(_evaluate, tpe, ids, steps=10, trials=6)
    with pytest.raises(ValueError, match="same experiment fingerprint"):
        run_study(_evaluate, cma, ids, steps=11, trials=1, sampler="cmaes", tpe_source=tpe)
    run_study(_evaluate, cma, ids, steps=10, trials=4, sampler="cmaes", tpe_source=tpe)
    run_study(_evaluate, cma, ids, steps=10, trials=16, sampler="cmaes")
    run_study(_evaluate, uninterrupted, ids, steps=10, trials=16, sampler="cmaes", tpe_source=tpe)
    data = _study(cma)
    tpe_best = artifacts.best_trial(_study(tpe))
    assert data["settings"]["cmaes"]["center"] == tpe_best["params"]
    assert data["settings"]["cmaes"]["sigma"] == 0.15
    assert [row["params"] for row in data["trials"]] == [
        row["params"] for row in _study(uninterrupted)["trials"]
    ]
    assert {row["cma_generation"] for row in data["trials"]} == {0, 1}
    assert all(set(row["params"]) == {spec.name for spec in search_specs()} for row in data["trials"])
    assert all(type(row["params"]["coast_window_min"]) is int for row in data["trials"])
    assert all(row["params"]["coast_window_min"] % 5 == 0 for row in data["trials"])
    assert all(row["params"]["holiday_grace_min"] % 5 == 0 for row in data["trials"])
    for row in data["trials"]:
        optuna_search.load_config(row["config"])
        assert len(row["cma_vector"]) == 16


def test_top8_exports_and_analysis_use_compatible_completed_trials(tmp_path):
    ids = ("test/scenario",)
    tpe, cma = tmp_path / "tpe", tmp_path / "cma"
    run_study(_evaluate, tpe, ids, steps=10, trials=6)
    run_study(_evaluate, cma, ids, steps=10, trials=6, sampler="cmaes", tpe_source=tpe)
    studies = results.load_matching_studies([tpe, cma / "study.json"])
    target = tmp_path / "top"
    bundle = results.export_top(studies, target)
    assert len(bundle["candidates"]) == 8
    assert {row["sampler"] for row in bundle["candidates"]} == {"tpe", "cmaes"}
    assert len({artifacts.fingerprint(row["trial"]["config"]) for row in bundle["candidates"]}) == 8
    assert artifacts.read_json(target / "baseline_config.json") == PolicyConfig().to_dict()
    assert all(row["trial"]["config"] == artifacts.read_json(target / row["config_file"])
               for row in bundle["candidates"])
    assert (target / "ranking.csv").is_file()

    plots = tmp_path / "plots"
    results.plot_results(studies, plots)
    from PIL import Image

    with Image.open(plots / "history.png") as image:
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    assert (plots / "climate_losses.csv").is_file()

    other = tmp_path / "other"
    run_study(_evaluate, other, ids, steps=20, trials=1)
    with pytest.raises(ValueError, match="same experiment fingerprint"):
        results.load_matching_studies([tpe, other])


def test_holdout_adapter_requires_twelve_explicit_disjoint_scenarios(tmp_path):
    import shutil

    path = tmp_path / "manifest.json"
    entries_6 = [{"scenario_id": f"holdout_{n}/minneapolis_1", "directory": f"building_{n}/minneapolis_1"}
                 for n in range(6)]
    artifacts.write_json(path, {"scenarios": entries_6})
    assert len(validate.holdout_folders(path)) == 6
    entries = [{"scenario_id": f"holdout_{n}/minneapolis_1", "directory": f"building_{n}/minneapolis_1"}
               for n in range(12)]
    artifacts.write_json(path, {"scenarios": entries})
    assert len(validate.holdout_folders(path)) == 12
    entries[0]["scenario_id"] = QUICK_8[0]
    artifacts.write_json(path, {"scenarios": entries})
    with pytest.raises(ValueError, match="Train scenario"):
        validate.holdout_folders(path)

    # Copied Train scenario outside TRAIN_ROOT must be rejected by content signature
    copied_dir = tmp_path / "copied_train" / "fairbanks_1"
    shutil.copytree(simulator_eval.TRAIN_ROOT / QUICK_8[0], copied_dir)
    artifacts.write_json(path, {"scenarios": [{"scenario_id": "fake_copy/fairbanks_1", "directory": str(copied_dir)}]})
    with pytest.raises(ValueError, match="Train scenario"):
        validate.holdout_folders(path)


def test_multiple_tpe_seeds_keep_distinct_trials_configs_and_plot_history(tmp_path, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    ids = ("test/scenario",)
    run_study(_evaluate, first, ids, steps=10, trials=6, seed=42)
    run_study(_evaluate, second, ids, steps=10, trials=6, seed=43)
    studies = results.load_matching_studies([first, second])
    rows = results.complete_trials(studies)
    assert len(rows) == 12
    assert len({(row["study_label"], row["number"]) for row in rows}) == 12
    bundle = results.export_top(studies, tmp_path / "top")
    assert len(bundle["sources"]) == 2
    files = [row["config_file"] for row in bundle["candidates"]]
    assert len(files) == len(set(files)) == 8
    assert all(
        artifacts.read_json(tmp_path / "top" / row["config_file"]) == row["trial"]["config"]
        for row in bundle["candidates"]
    )
    results.plot_results(studies, tmp_path / "plots")
    import csv

    with (tmp_path / "plots" / "history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    assert {row["sampler"] for row in history} == {"tpe_seed42", "tpe_seed43"}
    assert all(int(row["completed"]) <= 6 for row in history)
    capsys.readouterr()
    results.main(["best-source", str(first), str(second)])
    source = Path(capsys.readouterr().out.strip())
    expected = min(zip((first, second), studies), key=lambda pair: artifacts.best_trial(pair[1])["objective"])[0]
    assert source == expected.resolve()
    with pytest.raises(ValueError, match="distinct sampler and seed"):
        results.load_matching_studies([first, first / "study.json"])


def test_ctrl_c_persists_failed_attempt_and_allows_baseline_retry(tmp_path):
    def interrupted(config, scenario_ids, steps):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_study(interrupted, tmp_path, ("test/scenario",), steps=10, trials=1)
    failed = _study(tmp_path)["trials"][0]
    assert failed["state"] == "FAIL"
    assert "KeyboardInterrupt" in failed["error"]
    assert failed["config"] == PolicyConfig().to_dict()
    assert (tmp_path / "trial_0000" / "result.json").is_file()
    run_study(_evaluate, tmp_path, ("test/scenario",), steps=10, trials=1)
    assert [row["state"] for row in _study(tmp_path)["trials"]] == ["FAIL", "COMPLETE"]


def test_ctrl_c_terminates_worker_processes_before_executor_shutdown(monkeypatch):
    calls = []
    active = SimpleNamespace(
        is_alive=lambda: True, terminate=lambda: calls.append("terminate")
    )
    finished = SimpleNamespace(
        is_alive=lambda: False, terminate=lambda: pytest.fail("Terminated finished worker")
    )
    executor = SimpleNamespace(
        _processes={1: active, 2: finished},
        shutdown=lambda **kwargs: calls.append(("shutdown", kwargs)),
    )
    monkeypatch.setattr(simulator_eval, "ProcessPoolExecutor", lambda **kwargs: executor)
    with pytest.raises(KeyboardInterrupt):
        with simulator_eval.make_executor(2, 2):
            raise KeyboardInterrupt
    assert calls == ["terminate", ("shutdown", {"wait": True, "cancel_futures": True})]


@pytest.mark.parametrize("saved_aggregate", [False, True])
def test_restart_revalidates_steps_and_recovers_complete_worker_files(tmp_path, saved_aggregate):
    ids = ("test/scenario",)
    config = PolicyConfig(margin_heat_k=0.5)
    run_study(_evaluate, tmp_path, ids, steps=10, trials=1)
    with artifacts.study_storage(tmp_path) as storage:
        study = optuna.load_study(study_name="transfer-v23-tpe", storage=storage)
        stale = study.ask()
        stale.set_user_attr("config", config.to_dict())
        if saved_aggregate:
            metrics = score_results(_evaluate(config, ids, 9), ids, 9)
            stale.set_user_attr("metrics", metrics)
        else:
            worker_dir = tmp_path / f"trial_{stale.number:04d}" / "scenarios"
            worker_dir.mkdir(parents=True)
            artifacts.write_json(worker_dir / "00.json", {
                "scenario_id": ids[0], "total_reward": -5.0,
                "total_steps": 10, "elapsed_seconds": 0.1,
            })
    run_study(_evaluate, tmp_path, ids, steps=10, trials=2)
    recovered = _study(tmp_path)["trials"][stale.number]
    if saved_aggregate:
        assert recovered["state"] == "FAIL"
        assert "expected 10 steps, got 9" in recovered["error"]
    else:
        assert recovered["state"] == "COMPLETE"
        assert recovered["objective"] == pytest.approx(0.625)
        assert recovered["elapsed_seconds"] == pytest.approx(0.1)


def test_v30_pipeline_hardening_cliffs_seeds_recovery_and_windows_paths(tmp_path):
    import datetime

    # 1. score_results aggregates and penalizes severe_regret_steps
    ids = ("test/s1", "test/s2")
    clean = {k: ScenarioResult(-0.82, 100, 1.0, severe_regret_steps=0) for k in ids}
    cliff = {
        "test/s1": ScenarioResult(-0.80, 100, 1.0, severe_regret_steps=5),
        "test/s2": ScenarioResult(-0.80, 100, 1.0, severe_regret_steps=0),
    }
    assert score_results(cliff, ids, 100)["value"] > score_results(clean, ids, 100)["value"]
    assert score_results(cliff, ids, 100)["severe_regret_steps"] == 5

    # 2. select_top excludes worse-than-baseline cliff outliers and supports limit=0
    base = PolicyConfig().to_dict()
    ss = [
        {"name": s.name, "low": s.low, "high": s.high, "kind": s.kind}
        for s in search_specs()
    ]
    st = {
        "study_name": "v30_tpe",
        "settings": {
            "sampler": "tpe",
            "sampler_seed": 42,
            "experiment_sha256": "abc",
            "experiment": {"default_config": base, "search_space": ss},
        },
        "trials": [
            {
                "number": 0, "state": "COMPLETE", "objective": 0.018, "sampler": "tpe",
                "sampler_seed": 42, "is_default_config": True, "params": base, "config": base,
                "metrics": {"mean_loss": 0.01, "cvar_20": 0.032, "severe_regret_steps": 0, "scenarios": {}},
            }
        ],
    }
    for i in range(1, 20):
        cfg = dict(base)
        cfg["margin_cool_k"] = 0.25 + 0.001 * i
        st["trials"].append({
            "number": i, "state": "COMPLETE", "objective": 0.013 + 0.0001 * i, "sampler": "tpe",
            "sampler_seed": 42, "is_default_config": False, "params": cfg, "config": cfg,
            "metrics": {"mean_loss": 0.01, "cvar_20": 0.02, "severe_regret_steps": 0, "scenarios": {}},
        })
    for j in range(4):
        cfg = dict(base)
        cfg["eco_frost_temp_k"] = 281.5
        cfg["kp_ahu"] = 0.9 - 0.1 * j
        st["trials"].append({
            "number": 30 + j, "state": "COMPLETE", "objective": 0.20 + 0.01 * j, "sampler": "tpe",
            "sampler_seed": 42, "is_default_config": False, "params": cfg, "config": cfg,
            "metrics": {"mean_loss": 0.1, "cvar_20": 0.4, "severe_regret_steps": 100, "scenarios": {}},
        })
    top = results.select_top([st], limit=8)
    assert len(top) == 8
    assert all(results._trial_severe_steps(t) == 0 for t in top)
    assert results.select_top([st], limit=0) == []

    # 3. Adjacent seeds derive collision-free CMA-ES Gen-0 and TPE proposal seeds
    cma1, cma2 = tmp_path / "cma1", tmp_path / "cma2"
    tpe_src = tmp_path / "tpe_src"
    run_study(_evaluate, tpe_src, ("test/scenario",), steps=10, trials=5, seed=42)
    run_study(_evaluate, cma1, ("test/scenario",), steps=10, trials=4, seed=142, sampler="cmaes", tpe_source=tpe_src)
    run_study(_evaluate, cma2, ("test/scenario",), steps=10, trials=4, seed=143, sampler="cmaes", tpe_source=tpe_src)
    p1 = [t["params"] for t in _study(cma1)["trials"]]
    p2 = [t["params"] for t in _study(cma2)["trials"]]
    assert p1[1:] != p2[:-1]

    # 4. _recover_running handles corrupt scenario JSON without crashing
    t_corrupt = tmp_path / "corrupt"
    run_study(_evaluate, t_corrupt, ("test/scenario",), steps=10, trials=1)
    with artifacts.study_storage(t_corrupt) as storage:
        st_c = optuna.load_study(study_name="transfer-v23-tpe", storage=storage)
        bad_tr = st_c.ask()
        bad_tr.set_user_attr("config", base)
        bad_sc = t_corrupt / f"trial_{bad_tr.number:04d}" / "scenarios"
        bad_sc.mkdir(parents=True)
        (bad_sc / "00.json").write_text("{corrupt", encoding="utf-8")
    run_study(_evaluate, t_corrupt, ("test/scenario",), steps=10, trials=2)
    assert _study(t_corrupt)["trials"][bad_tr.number]["state"] == "FAIL"

    # 5. _gin_file handles Windows backslashes safely
    gin_win = 'floor_plan_filepath = "smart_buildings\\training_scenarios\\building_train_1\\fairbanks_1\\floor_plan.npy"\n'
    assert simulator_eval._gin_file(gin_win, "floor_plan_filepath").name == "floor_plan.npy"

    # 6. load_config canonicalizes int/float hashes
    c_int = {**base, "precool_tou_delta_k": 0}
    c_flt = {**base, "precool_tou_delta_k": 0.0}
    assert artifacts.fingerprint(optuna_search.load_config(c_int).to_dict()) == artifacts.fingerprint(
        optuna_search.load_config(c_flt).to_dict()
    )
