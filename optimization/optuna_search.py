"""Tune the v2.3 transfer controller on Train with TPE and a CVaR objective."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sqlite3
import subprocess
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
from optuna.trial import TrialState

from optimization import simulator_eval
from optimization.simulator_eval import QUICK_8, ScenarioResult
from smart_buildings.baselines.g36_components import (
    POLICY_CONFIG_SCHEMA_VERSION,
    ParamSpec,
    PolicyConfig,
)

_STUDY_NAME = "transfer-v23"
_STARTUP_TRIALS = 3
_INACTIVE_V23 = {
    "damper_full_k",  # Stored in zone metadata; airflow math uses other inputs.
    "reheat_expand_thresh",  # No controller read.
    "rls_forget_lambda",  # The built-in estimator uses 0.9985.
}
Evaluator = Callable[[PolicyConfig, tuple[str, ...], int], Mapping[str, ScenarioResult]]


def search_specs() -> tuple[ParamSpec, ...]:
    """Use the frozen bounds for the fields read by the v2.3 controller."""
    if POLICY_CONFIG_SCHEMA_VERSION != "v2.1":
        raise ValueError("The v2.3 search requires PolicyConfig schema v2.1")
    return tuple(
        spec for spec in PolicyConfig.optuna_specs() if spec.name not in _INACTIVE_V23
    )


def score_results(
    results: Mapping[str, ScenarioResult], scenario_ids: tuple[str, ...], steps: int
) -> dict:
    """Compute the mean and the fractional worst 20% of per-scenario losses."""
    if steps <= 0 or not scenario_ids or len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError("Scoring needs positive steps and unique, nonempty scenarios")
    if results.keys() != set(scenario_ids):
        raise ValueError("Evaluator results do not match the requested scenarios")

    scenarios = {}
    for name in scenario_ids:
        result = results[name]
        if result.total_steps != steps:
            raise ValueError(
                f"{name}: expected {steps} steps, got {result.total_steps}"
            )
        if not math.isfinite(result.total_reward):
            raise ValueError(f"{name}: expected a finite reward")
        scenarios[name] = {
            **asdict(result),
            "loss": abs(result.total_reward / steps),
        }

    losses = sorted((row["loss"] for row in scenarios.values()), reverse=True)
    tail_count = len(losses) / 5
    whole = int(tail_count)
    tail_sum = math.fsum(losses[:whole])
    if tail_count > whole:
        tail_sum += (tail_count - whole) * losses[whole]
    mean_loss = math.fsum(losses) / len(losses)
    cvar_20 = tail_sum / tail_count
    return {
        "mean_loss": mean_loss,
        "cvar_20": cvar_20,
        "value": mean_loss + 0.25 * cvar_20,
        "scenarios": scenarios,
    }


def _git_provenance() -> dict[str, str]:
    def git(*args: str) -> bytes:
        return subprocess.check_output(("git", *args), cwd=simulator_eval.REPO_ROOT)

    digest = sha256(git("diff", "--binary", "HEAD", "--", "smart_buildings"))
    for module in (Path(__file__), Path(simulator_eval.__file__)):
        digest.update(sha256(module.read_bytes()).digest())
    return {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "evaluation_source_sha256": digest.hexdigest(),
    }


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _export(study: optuna.Study, output: Path, settings: dict) -> None:
    trials = study.get_trials(deepcopy=False)
    completed = [trial for trial in trials if trial.state == TrialState.COMPLETE]
    best = min(completed, key=lambda trial: (trial.value, trial.number), default=None)
    if best is not None:
        _write_json(output / "best_config.json", best.user_attrs["config"])

    _write_json(
        output / "study.json",
        {
            "study_name": study.study_name,
            "settings": settings,
            "best_trial": best.number if best is not None else None,
            "trials": [
                {
                    "number": trial.number,
                    "state": trial.state.name,
                    "params": trial.params,
                    "started_at": trial.datetime_start.isoformat()
                    if trial.datetime_start
                    else None,
                    "completed_at": trial.datetime_complete.isoformat()
                    if trial.datetime_complete
                    else None,
                    **trial.user_attrs,
                }
                for trial in trials
            ],
        },
    )


def _optimize(evaluate: Evaluator, output: Path, settings: dict, target: int) -> None:
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{(output / 'study.sqlite3').as_posix()}"
    )
    if any(study.study_name != _STUDY_NAME for study in storage.get_all_studies()):
        storage.remove_session()
        raise ValueError(
            "Output directory contains another study. Use a new output directory."
        )
    study = optuna.create_study(
        study_name=_STUDY_NAME,
        storage=storage,
        direction="minimize",
        load_if_exists=True,
    )

    saved = study.user_attrs.get("settings")
    if saved != settings:
        if saved is not None or study.get_trials(deepcopy=False):
            storage.remove_session()
            raise ValueError("Study settings differ. Use a new output directory.")
        study.set_user_attr("settings", settings)

    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)

    specs = search_specs()
    default = PolicyConfig()
    default.validate_optuna_bounds()
    if not study.get_trials(
        deepcopy=False, states=(TrialState.COMPLETE, TrialState.WAITING)
    ):
        study.enqueue_trial({spec.name: getattr(default, spec.name) for spec in specs})

    scenario_ids = tuple(settings["scenario_ids"])
    steps = settings["steps"]

    def objective(trial: optuna.Trial) -> float:
        sampled = {}
        for spec in specs:
            if spec.kind == "int":
                sampled[spec.name] = trial.suggest_int(
                    spec.name, int(spec.low), int(spec.high)
                )
            else:
                sampled[spec.name] = trial.suggest_float(spec.name, spec.low, spec.high)

        config = replace(default, **sampled)
        config.validate_optuna_bounds()
        trial.set_user_attr("config", config.to_dict())
        trial.set_user_attr("is_default_config", config == default)
        trial_dir = output / f"trial_{trial.number:04d}"
        trial_dir.mkdir()
        started = perf_counter()
        print(
            f"Trial {trial.number}: {len(scenario_ids)} scenarios x {steps} steps",
            flush=True,
        )
        try:
            metrics = score_results(
                evaluate(config, scenario_ids, steps), scenario_ids, steps
            )
            trial.set_user_attr("metrics", metrics)
            _write_json(
                trial_dir / "result.json",
                {"config": config.to_dict(), **metrics},
            )
            return metrics["value"]
        except Exception as exc:
            trial.set_user_attr("error", str(exc))
            raise
        finally:
            trial.set_user_attr("elapsed_seconds", perf_counter() - started)

    try:
        while (
            len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
            < target
        ):
            # Derive each trial's sampler seed from its number. Relaunching the
            # command continues the same proposal sequence after completed trials.
            trials = study.get_trials(deepcopy=False)
            waiting = [
                trial.number for trial in trials if trial.state == TrialState.WAITING
            ]
            next_number = waiting[0] if waiting else len(trials)
            study.sampler = optuna.samplers.TPESampler(
                seed=(settings["sampler_seed"] + next_number) % (2**32),
                n_startup_trials=_STARTUP_TRIALS,
            )
            study.optimize(objective, n_trials=1)
            _export(study, output, settings)
    finally:
        try:
            _export(study, output, settings)
        finally:
            storage.remove_session()


def run_study(
    evaluate: Evaluator,
    output: Path,
    scenario_ids: tuple[str, ...],
    *,
    steps: int = 2016,
    trials: int = 5,
    seed: int = 42,
) -> None:
    """Run or resume up to the requested total of successfully completed trials."""
    if not scenario_ids or len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Scenario IDs must be nonempty and unique")
    if steps <= 0 or trials <= 0:
        raise ValueError("Steps and trial count must be positive")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be in [0, 2**32)")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "schema": POLICY_CONFIG_SCHEMA_VERSION,
        "optuna_version": optuna.__version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scenario_ids": list(scenario_ids),
        "steps": steps,
        "sampler_seed": seed,
        "simulator_seed_source": "scenario Gin and simulator component defaults",
        "sampler_startup_trials": _STARTUP_TRIALS,
        "objective": "mean_absolute_reward_per_step + 0.25 * cvar_20",
        "search_space": [asdict(spec) for spec in search_specs()],
        "default_config": PolicyConfig().to_dict(),
        **_git_provenance(),
    }
    # A separate SQLite transaction serializes launchers without blocking
    # Optuna's own database writes. OS locks are released if a launcher exits.
    with closing(sqlite3.connect(output / "launcher.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"Could not lock study directory {output}: {exc}"
            ) from exc
        _optimize(evaluate, output, settings, trials)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument(
        "--trials", type=int, default=5, help="Target total COMPLETE trials"
    )
    parser.add_argument("--seed", type=int, default=42, help="Optuna sampler seed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--scenario",
        action="append",
        help="Train scenario ID; repeat to override quick-8",
    )
    args = parser.parse_args(argv)
    if args.workers <= 0:
        parser.error("--workers must be positive")
    scenario_ids = tuple(args.scenario) if args.scenario else QUICK_8
    unavailable = set(scenario_ids) - simulator_eval.train_scenarios()
    if unavailable:
        parser.error(f"Unknown Train scenario IDs: {sorted(unavailable)}")
    simulator_eval.configure_worker_threads()
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(scenario_ids)),
        mp_context=get_context("spawn"),
    ) as executor:
        run_study(
            simulator_eval.SimulatorEvaluator(executor),
            args.output,
            scenario_ids,
            steps=args.steps,
            trials=args.trials,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
