"""Tune the v2.3 transfer controller on Train with TPE and CMA-ES."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sqlite3
import subprocess
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from optimization import artifacts, simulator_eval
from optimization.simulator_eval import QUICK_8, ScenarioResult
from smart_buildings.baselines.g36_components import (
    POLICY_CONFIG_SCHEMA_VERSION,
    ParamSpec,
    PolicyConfig,
)

if TYPE_CHECKING:
    import optuna

_STARTUP_TRIALS = 3
CLIFF_PENALTY_PER_STEP = 0.005
_FIVE_MIN_STEP_PARAMS = {"coast_window_min", "holiday_grace_min"}
_INACTIVE_V23 = {
    "damper_full_k": "stored in zone metadata only",
    "reheat_expand_thresh": "no controller read",
    "rls_forget_lambda": "calibrated at 0.9985 for weekend covariance retention",
    "lunch_relax_k": "0 LUNCH_VACANCY steps across all 30 Train scenarios",
}
Evaluator = Callable[[PolicyConfig, tuple[str, ...], int], Mapping[str, ScenarioResult]]


def _derive_trial_seed(sampler_seed: int, trial_number: int) -> int:
    return int(
        np.random.SeedSequence([sampler_seed, trial_number]).generate_state(
            1, dtype=np.uint32
        )[0]
    )


def _spec_step(spec: ParamSpec) -> int:
    return 5 if spec.name in _FIVE_MIN_STEP_PARAMS else 1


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
        if not math.isfinite(result.elapsed_seconds) or result.elapsed_seconds < 0:
            raise ValueError(f"{name}: invalid runtime")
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
    severe_regret_steps = sum(int(row["severe_regret_steps"]) for row in scenarios.values())
    raw_value = mean_loss + 0.25 * cvar_20
    value = raw_value + CLIFF_PENALTY_PER_STEP * severe_regret_steps
    if not math.isfinite(value):
        raise ValueError("Expected a finite objective")
    return {
        "mean_loss": mean_loss,
        "cvar_20": cvar_20,
        "raw_value": raw_value,
        "severe_regret_steps": severe_regret_steps,
        "value": value,
        "scenarios": scenarios,
    }


def load_config(data: dict) -> PolicyConfig:
    """Validate the whole handoff before PolicyConfig.from_dict filters keys."""
    default = PolicyConfig().to_dict()
    if not isinstance(data, dict) or data.keys() != default.keys():
        raise ValueError("Expected exactly the 24 PolicyConfig fields")
    normalized = {}
    for name, value in data.items():
        expected = type(default[name])
        types = (int,) if expected is int else (int, float)
        if type(value) not in types or not math.isfinite(value):
            raise ValueError(f"Invalid PolicyConfig.{name}: expected a finite {expected.__name__}")
        normalized[name] = expected(value)
    config = PolicyConfig.from_dict(normalized)
    config.validate_optuna_bounds()
    return config


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def _git_provenance() -> dict:
    root = simulator_eval.REPO_ROOT

    def git(*args: str) -> str:
        try:
            return subprocess.check_output(
                ("git", *args), cwd=root, text=True, stderr=subprocess.PIPE
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            raise RuntimeError(f"Git provenance unavailable ({' '.join(args)}): {exc}") from exc

    # Hash LF-normalized tracked sources (+ optimization files) so CRLF or scratch scripts don't break resume.
    tracked_raw = subprocess.check_output(
        ("git", "ls-files", "-z", "--", "smart_buildings"), cwd=root
    )
    sources = sorted(
        root / Path(rel.decode("utf-8"))
        for rel in tracked_raw.split(b"\0")
        if rel.endswith(b".py") and (root / Path(rel.decode("utf-8"))).is_file()
    )
    sources += [
        root / "optimization" / name
        for name in ("optuna_search.py", "simulator_eval.py", "artifacts.py", "cma_sampler.py")
    ]
    hashes = {
        path.relative_to(root).as_posix(): sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for path in sources
    }
    return {
        "baseline_sha": git("rev-parse", "v2.3^{commit}"),
        "baseline_gate_a": "provisional",
        "execution_commit": git("rev-parse", "HEAD"),
        "evaluation_source_sha256": artifacts.fingerprint(hashes),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "machine": platform.machine(),
            "packages": {name: _pkg_version(name) for name in (
                "numpy", "pandas", "scipy", "numba", "llvmlite", "gin-config",
                "gymnasium", "holidays", "optuna", "sqlalchemy", "pyyaml",
                "protobuf", "pytz", "opencv-python", "absl-py", "scikit-learn",
            )},
        },
    }


def _recover_running(study: optuna.Study, output: Path, scenario_ids: tuple[str, ...], steps: int) -> None:
    from optuna.trial import TrialState

    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        partial: dict = {}
        try:
            partial = artifacts.scenario_records(output / f"trial_{trial.number:04d}")
            load_config(trial.user_attrs["config"])
            saved_metrics = trial.user_attrs.get("metrics")
            records = saved_metrics["scenarios"] if saved_metrics is not None else partial
            if any("error" in row for row in records.values()):
                raise ValueError("One or more scenario workers failed")
            results = {
                name: ScenarioResult(**{key: value for key, value in row.items() if key != "loss"})
                for name, row in records.items()
            }
            # Recheck both aggregate metrics and per-worker recovery files before
            # promoting a trial interrupted between evaluation and study.tell().
            metrics = score_results(results, scenario_ids, steps)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError) as exc:
            study._storage.set_trial_user_attr(
                trial._trial_id, "error", f"Launcher stopped before the trial completed: {exc}"
            )
            study._storage.set_trial_user_attr(trial._trial_id, "scenario_progress", partial)
            study.tell(trial.number, state=TrialState.FAIL)
        else:
            recovered_elapsed = sum(float(row.get("elapsed_seconds", 0.0)) for row in records.values())
            study._storage.set_trial_user_attr(trial._trial_id, "elapsed_seconds", recovered_elapsed)
            study._storage.set_trial_user_attr(trial._trial_id, "metrics", metrics)
            study.tell(trial.number, metrics["value"])


def _cma_settings(source: Path, experiment_sha: str, sigma: float) -> dict:
    data = artifacts.load_snapshot(source)
    settings = data["settings"]
    if settings["sampler"] != "tpe" or settings["experiment_sha256"] != experiment_sha:
        raise ValueError("CMA-ES requires a TPE source with the same experiment fingerprint")
    best = artifacts.best_trial(data)
    if best is None:
        raise ValueError("CMA-ES needs at least one COMPLETE TPE trial")
    return {
        "center": {
            spec.name: best["params"][spec.name] for spec in search_specs()
            if spec.low != spec.high
        },
        "sigma": sigma,
        "method": "cmaes.CMAwM",
        "cmaes_version": version("cmaes"),
        "tpe_trial_number": best["number"],
        "tpe_objective": best["objective"],
        "tpe_sampler_seed": settings["sampler_seed"],
    }


class TrialEvaluationError(RuntimeError):
    """A recorded attempt failed without invalidating the study."""


def _run_trials(study, evaluate, output, settings, target, max_failures):
    import optuna
    from optuna.trial import TrialState
    from optimization.cma_sampler import WarmCmaSampler

    experiment = settings["experiment"]
    scenario_ids = tuple(experiment["scenario_ids"])
    steps = experiment["steps"]
    specs = search_specs()
    default = PolicyConfig()
    sampler_seed = settings["sampler_seed"]
    _recover_running(study, output, scenario_ids, steps)

    def objective(trial: optuna.Trial) -> float:
        started = perf_counter()
        trial_dir = output / f"trial_{trial.number:04d}"
        try:
            trial_dir.mkdir(exist_ok=True)
            trial.set_user_attr("proposal_seed", _derive_trial_seed(sampler_seed, trial.number))
            sampled = {}
            for spec in specs:
                if spec.kind == "int":
                    sampled[spec.name] = trial.suggest_int(
                        spec.name, int(spec.low), int(spec.high), step=_spec_step(spec)
                    )
                else:
                    sampled[spec.name] = trial.suggest_float(spec.name, spec.low, spec.high)
            config = replace(default, **sampled)
            config.validate_optuna_bounds()
            trial.set_user_attr("config", config.to_dict())
            trial.set_user_attr("is_default_config", config == default)
            if isinstance(study.sampler, WarmCmaSampler):
                for name, value in study.sampler.proposal.items():
                    trial.set_user_attr(name, value)
            print(f"Trial {trial.number}: {len(scenario_ids)} scenarios x {steps} steps", flush=True)
            if isinstance(evaluate, simulator_eval.SimulatorEvaluator):
                results = evaluate(config, scenario_ids, steps, trial_dir)
            else:
                results = evaluate(config, scenario_ids, steps)
            metrics = score_results(results, scenario_ids, steps)
            trial.set_user_attr("metrics", metrics)
            return metrics["value"]
        except (Exception, KeyboardInterrupt) as exc:
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            trial.set_user_attr("traceback", traceback.format_exc())
            try:
                partial = artifacts.scenario_records(trial_dir)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                partial = {}
            if partial:
                trial.set_user_attr("scenario_progress", partial)
            if isinstance(exc, (KeyboardInterrupt, BrokenProcessPool)):
                raise
            raise TrialEvaluationError(str(exc)) from exc
        finally:
            trial.set_user_attr("elapsed_seconds", perf_counter() - started)

    complete = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
    failures = successes = 0
    started = perf_counter()
    if settings["sampler"] == "cmaes":
        warm = settings["cmaes"]
        study.sampler = WarmCmaSampler(specs, warm["center"], warm["sigma"], sampler_seed)
    try:
        while complete < target:
            trials = study.get_trials(deepcopy=False)
            if settings["sampler"] == "tpe":
                waiting = next((trial.number for trial in trials if trial.state == TrialState.WAITING), None)
                if not complete and waiting is None:
                    study.enqueue_trial({spec.name: getattr(default, spec.name) for spec in specs})
                    waiting = len(trials)
                next_number = len(trials) if waiting is None else waiting
                study.sampler = optuna.samplers.TPESampler(
                    seed=_derive_trial_seed(sampler_seed, next_number),
                    n_startup_trials=_STARTUP_TRIALS,
                )
            study.optimize(objective, n_trials=1, catch=(TrialEvaluationError,))
            last = study.get_trials(deepcopy=False)[-1]
            artifacts.export_study(study, output, last.number)
            if last.state == TrialState.COMPLETE:
                complete += 1
                successes += 1
            else:
                failures += 1
            elapsed = perf_counter() - started
            eta = f"{(target - complete) * elapsed / successes:.0f}s" if successes else "pending"
            best = f"{study.best_value:.9g}" if complete else "pending"
            print(
                f"{settings['sampler']}: {complete}/{target} COMPLETE, "
                f"{failures} failed this run, best={best}, elapsed={elapsed:.1f}s, ETA={eta}",
                flush=True,
            )
            if failures >= max_failures:
                raise RuntimeError(f"Reached {max_failures} failed attempts: {last.user_attrs.get('error')}")
    finally:
        artifacts.export_study(study, output)


def run_study(
    evaluate: Evaluator,
    output: Path,
    scenario_ids: tuple[str, ...],
    *,
    steps: int = 2016,
    trials: int | None = None,
    seed: int = 42,
    sampler: str = "tpe",
    tpe_source: Path | None = None,
    sigma: float = 0.15,
    max_failures: int = 3,
) -> None:
    """Run or resume up to a target total of successfully completed trials."""
    import optuna
    if sampler not in ("tpe", "cmaes"):
        raise ValueError("Sampler must be tpe or cmaes")
    if trials is None:
        trials = 200 if sampler == "tpe" else 60
    if not scenario_ids or len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Scenario IDs must be nonempty and unique")
    if min(steps, trials, max_failures) <= 0:
        raise ValueError("Steps, trial count and maximum failures must be positive")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be in [0, 2**32)")
    if not 0 < sigma <= 1 or (sampler == "tpe" and tpe_source is not None):
        raise ValueError("Use a normalized sigma in (0, 1] and a TPE source only for CMA-ES")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = getattr(evaluate, "manifest", None)
    if manifest is None:
        manifest = [{"scenario_id": scenario_id} for scenario_id in scenario_ids]
    if [row["scenario_id"] for row in manifest] != list(scenario_ids):
        raise ValueError("Evaluator manifest does not match the requested scenario order")
    experiment = {
        "schema": POLICY_CONFIG_SCHEMA_VERSION,
        "scenario_ids": list(scenario_ids),
        "scenario_manifest": manifest,
        "steps": steps,
        "objective": "mean_absolute_reward_per_step + 0.25 * fractional_cvar_20",
        "search_space": [asdict(spec) for spec in search_specs()],
        "default_config": PolicyConfig().to_dict(),
        "inactive_parameters": _INACTIVE_V23,
        "controller_flags": {"use_rls": True, "use_v23_bleed": True},
        **_git_provenance(),
    }
    settings = {
        "format_version": artifacts.FORMAT_VERSION,
        "experiment": experiment,
        "experiment_sha256": artifacts.fingerprint(experiment),
        "sampler": sampler,
        "sampler_seed": seed,
        "tpe_startup_trials": _STARTUP_TRIALS if sampler == "tpe" else None,
    }
    study_name = f"transfer-v23-{sampler}"
    # Separate SQLite lock permits concurrent readers and is released by the OS on exit.
    with closing(sqlite3.connect(output / "launcher.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError(f"Could not lock study directory {output}: {exc}") from exc

        with artifacts.study_storage(output) as storage:
            names = optuna.study.get_all_study_names(storage)
            if names and names != [study_name]:
                raise ValueError("Output directory contains another study. Use a new output directory.")
            study = optuna.create_study(
                study_name=study_name, storage=storage, direction="minimize", load_if_exists=True
            )
            saved = study.user_attrs.get("settings")
            if saved is not None:
                previous = {key: value for key, value in saved.items() if key != "cmaes"}
                if previous != settings:
                    raise ValueError("Study settings differ. Use a new output directory.")
            elif study.get_trials(deepcopy=False):
                raise ValueError("Study has trials without settings. Use a new output directory.")

            if sampler == "cmaes":
                if saved is None:
                    if tpe_source is None:
                        raise ValueError("A new CMA-ES study requires --tpe-source")
                    settings["cmaes"] = _cma_settings(tpe_source, settings["experiment_sha256"], sigma)
                else:
                    warm = saved["cmaes"]
                    if sigma != warm["sigma"] or version("cmaes") != warm["cmaes_version"]:
                        raise ValueError("Study settings differ for CMA-ES sigma or cmaes version")
                    if tpe_source is not None and _cma_settings(tpe_source, settings["experiment_sha256"], sigma) != warm:
                        raise ValueError("TPE warm start differs from the saved CMA-ES center")
                    settings["cmaes"] = warm

            if saved is None:
                study.set_user_attr("settings", settings)
            _run_trials(study, evaluate, output, settings, trials, max_failures)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampler", choices=("tpe", "cmaes"), default="tpe")
    parser.add_argument("--tpe-source", type=Path, help="Warm-start from a TPE directory or study.json")
    parser.add_argument("--sigma", type=float, default=0.15, help="CMA-ES initial normalized standard deviation")
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--trials", type=int, help="Target total COMPLETE trials (TPE 200, CMA-ES 60)")
    parser.add_argument("--seed", type=int, default=42, help="Optuna sampler seed, separate from Gin seeds")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-failures", type=int, default=3, help="Failed attempts allowed per launch")
    parser.add_argument("--scenario", action="append", help="Train scenario ID; repeat to override Quick-8")
    args = parser.parse_args(argv)
    scenario_ids = tuple(args.scenario) if args.scenario else QUICK_8
    try:
        folders = simulator_eval.training_folders(scenario_ids)
        with simulator_eval.make_executor(args.workers, len(scenario_ids)) as executor:
            run_study(
                simulator_eval.SimulatorEvaluator(executor, folders),
                args.output, scenario_ids, steps=args.steps, trials=args.trials,
                seed=args.seed, sampler=args.sampler, tpe_source=args.tpe_source,
                sigma=args.sigma, max_failures=args.max_failures,
            )
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Resume with the same experiment settings.\n")


if __name__ == "__main__":
    main()
