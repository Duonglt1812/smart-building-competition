"""TV2 search runner. Run the synthetic check with python -m optimization.optuna_search --demo."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import optuna
from sqlalchemy.pool import NullPool

from smart_buildings.baselines.g36_components import PolicyConfig

# Initial ranges for active v2.0 controls. Revisit once TV1 finalizes v2.1.
FLOAT_RANGES = {
    "margin_heat_k": (0.15, 0.50),
    "margin_cool_k": (0.15, 0.55),
    "cool_gain": (2.0, 4.0),
    "kp_ahu": (0.30, 0.90),
    "ki_ahu": (0.15, 0.55),
    "damper_starve_thresh": (0.75, 0.95),
    "p_step_up": (0.04, 0.12),
    "p_step_down": (0.02, 0.06),
}
HOLIDAY_GRACE_RANGE = (25, 55, 5)
STUDY_NAME = "tv2-optuna"
DEMO_SCENARIOS = tuple(f"demo/scenario_{i}" for i in range(1, 9))


@dataclass(frozen=True)
class ScenarioResult:
    total_reward: float
    total_steps: int


# Evaluate (config, scenario IDs, steps, seed, trial output directory).
# Return one result per requested scenario ID. Use the same horizon for each.
Evaluator = Callable[
    [PolicyConfig, tuple[str, ...], int, int, Path], Mapping[str, ScenarioResult]
]


def cvar_20(losses: Sequence[float]) -> float:
    """Mean of the worst 20% of scenario loss, with fractional boundary weight."""
    if not losses or any(not math.isfinite(loss) or loss < 0 for loss in losses):
        raise ValueError("CVaR needs at least one finite, nonnegative loss")
    ordered = sorted(losses, reverse=True)
    whole, remainder = divmod(len(ordered), 5)
    if not whole:
        return ordered[0]
    tail_sum = math.fsum(ordered[:whole])
    if remainder:
        tail_sum += ordered[whole] * (remainder / 5)
    return tail_sum / (len(ordered) / 5)


def _git_metadata() -> dict[str, str | bool | None]:
    repo = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": bool(status.strip())}


def _write_json(path: Path, data: object) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _export(study: optuna.Study, output_dir: Path) -> None:
    trials = study.get_trials(deepcopy=False)
    best = min(
        (trial for trial in trials if trial.state == optuna.trial.TrialState.COMPLETE),
        key=lambda trial: trial.value,
        default=None,
    )
    if best is not None:
        _write_json(output_dir / "best_config.json", best.user_attrs["config"])
    _write_json(
        output_dir / "study.json",
        {
            "study_name": study.study_name,
            "settings": study.user_attrs["settings"],
            "best_trial": best.number if best is not None else None,
            "trials": [
                {
                    "number": trial.number,
                    "state": trial.state.name,
                    "objective": trial.value,
                    "params": trial.params,
                    "started_at": trial.datetime_start.isoformat() if trial.datetime_start else None,
                    "finished_at": (
                        trial.datetime_complete.isoformat() if trial.datetime_complete else None
                    ),
                    "duration_seconds": trial.duration.total_seconds() if trial.duration else None,
                    **trial.user_attrs,
                }
                for trial in trials
            ],
        },
    )


def run_search(
    *,
    output_dir: Path,
    evaluate: Evaluator,
    evaluation_id: str,
    scenario_ids: Sequence[str],
    steps: int,
    seed: int = 42,
    n_trials: int = 5,
) -> optuna.Study:
    """Run n_trials additional trials in a study owned by one runner process.

    Set evaluation_id to an identifier for the evaluator and scenario version.
    Reuse the output directory with the same settings to resume the study.
    The same evaluator seed is passed to each trial to make comparisons fair.
    """
    scenarios = tuple(scenario_ids)
    if not scenarios or len(set(scenarios)) != len(scenarios) or not all(scenarios):
        raise ValueError("Provide nonempty, distinct scenario IDs")
    if steps < 1 or n_trials < 1 or not 0 <= seed < 2**32:
        raise ValueError("Steps/trials must be positive and seed must be in [0, 2**32)")
    if not evaluation_id.strip():
        raise ValueError("Provide an evaluation_id")

    defaults = PolicyConfig()
    git = _git_metadata()
    settings = {
        "evaluation_id": evaluation_id,
        "scenario_ids": list(scenarios),
        "steps": steps,
        "seed": seed,
        "git_commit": git["git_commit"],
        "optuna_version": optuna.__version__,
        "objective": "mean_loss + 0.25 * cvar_20",
        "default_config": defaults.to_dict(),
        "search_space": {
            **{name: list(bounds) for name, bounds in FLOAT_RANGES.items()},
            "holiday_grace_min": list(HOLIDAY_GRACE_RANGE),
        },
    }
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Closing each SQLite connection lets callers move or remove the database on Windows.
    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{(output_dir / 'study.sqlite3').as_posix()}",
        engine_kwargs={"poolclass": NullPool},
    )
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="minimize",
        load_if_exists=True,
    )
    past_trials = study.get_trials(deepcopy=False)
    previous_settings = study.user_attrs.get("settings")
    if previous_settings is None and not past_trials:
        study.set_user_attr("settings", settings)
    elif previous_settings != settings:
        raise ValueError("Study settings differ. Use a new output directory for this run.")

    # Reopening a study restores trials, not the sampler's RNG state.
    sampler_seed = (seed + len(past_trials)) % 2**32
    study.sampler = optuna.samplers.TPESampler(seed=sampler_seed)
    if not past_trials:
        study.enqueue_trial(
            {name: settings["default_config"][name] for name in settings["search_space"]}
        )

    def objective(trial: optuna.Trial) -> float:
        params = {
            name: trial.suggest_float(name, low, high)
            for name, (low, high) in FLOAT_RANGES.items()
        }
        low, high, increment = HOLIDAY_GRACE_RANGE
        params["holiday_grace_min"] = trial.suggest_int(
            "holiday_grace_min", low, high, step=increment
        )
        config = replace(defaults, **params)
        trial_dir = output_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(exist_ok=False)
        trial.set_user_attr("config", config.to_dict())
        trial.set_user_attr("artifact_dir", trial_dir.name)
        trial.set_user_attr("git_dirty", git["git_dirty"])
        trial.set_user_attr("sampler_seed", sampler_seed)
        try:
            results = evaluate(config, scenarios, steps, seed, trial_dir)
            if set(results) != set(scenarios):
                raise ValueError("Evaluator must return exactly the requested scenario IDs")
            metrics = {}
            for scenario in scenarios:
                result = results[scenario]
                reward = float(result.total_reward)
                if result.total_steps != steps or not math.isfinite(reward):
                    raise ValueError(f"{scenario}: expected {steps} steps and finite reward")
                metrics[scenario] = {
                    "total_steps": steps,
                    "total_reward": reward,
                    "loss": abs(reward / steps),
                }
            losses = [metric["loss"] for metric in metrics.values()]
            mean_loss = math.fsum(losses) / len(losses)
            cvar = cvar_20(losses)
            value = mean_loss + 0.25 * cvar
        except Exception as exc:
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            raise
        trial.set_user_attr("scenarios", metrics)
        trial.set_user_attr("mean_loss", mean_loss)
        trial.set_user_attr("cvar_20", cvar)
        return value

    def export_trial(finished_study: optuna.Study, _trial: optuna.trial.FrozenTrial) -> None:
        _export(finished_study, output_dir)

    _export(study, output_dir)
    try:
        study.optimize(objective, n_trials=n_trials, callbacks=[export_trial])
    finally:
        _export(study, output_dir)
    return study


def _demo_evaluator(
    config: PolicyConfig, scenarios: tuple[str, ...], steps: int, seed: int, _trial_dir: Path
) -> Mapping[str, ScenarioResult]:
    """Synthetic rewards for exercising the runner without the simulator."""
    return {
        scenario: ScenarioResult(
            total_reward=-steps * (
                0.01
                + 0.002 * i
                + (config.margin_cool_k - (0.24 + 0.02 * i)) ** 2
                + (config.cool_gain - (2.9 + 0.05 * (seed % 7))) ** 2 / 20
            ),
            total_steps=steps,
        )
        for i, scenario in enumerate(scenarios)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True, help="Use synthetic rewards")
    parser.add_argument("--output-dir", type=Path, default=Path("results/tv2_optuna_demo"))
    parser.add_argument("--trials", type=int, default=5, help="Number of additional trials")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    study = run_search(
        output_dir=args.output_dir,
        evaluate=_demo_evaluator,
        evaluation_id="synthetic-demo-v1",
        scenario_ids=DEMO_SCENARIOS,
        steps=2016,
        seed=args.seed,
        n_trials=args.trials,
    )
    print(f"Synthetic demo: {len(study.trials)} trials, best trial {study.best_trial.number}")
    print(f"SQLite, metrics and best config: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
