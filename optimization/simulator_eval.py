"""Evaluate a trial's PolicyConfig through the starter kit simulator."""

from __future__ import annotations

import os
from concurrent.futures import Executor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from smart_buildings.baselines.g36_components import PolicyConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = REPO_ROOT / "smart_buildings" / "training_scenarios"

# All entries belong to training_set.yaml. Building 5 has four floors.
# Building 7 has the lowest exterior volumetric heat capacity in Train.
QUICK_8 = (
    "building_train_1/fairbanks_1",
    "building_train_2/phoenix_6",
    "building_train_4/denver_2",
    "building_train_5/fairbanks_5",
    "building_train_5/singapore_4",
    "building_train_7/phoenix_3",
    "building_train_7/atlanta_8",
    "building_train_8/singapore_7",
)


@dataclass(frozen=True)
class ScenarioResult:
    total_reward: float
    total_steps: int
    elapsed_seconds: float


def train_scenarios() -> set[str]:
    import yaml

    with (TRAIN_ROOT.parent / "training_set.yaml").open(encoding="utf-8") as stream:
        manifest = yaml.safe_load(stream)
    return {f"{item['building']}/{item['weather']}" for item in manifest["scenarios"]}


def _run_scenario(scenario_id: str, config: PolicyConfig, steps: int) -> ScenarioResult:
    from smart_buildings.baselines.transfer_policy import TransferPolicy
    from smart_buildings.evaluate import (
        SimulationTracker,
        create_building_meta_data,
        load_hybrid_environment,
        run_policy,
    )

    folder = TRAIN_ROOT / scenario_id
    start = perf_counter()
    # The scenario's Gin and component defaults own simulator and occupancy seeds.
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = create_building_meta_data(env, folder)
        policy = TransferPolicy(metadata, env.action_spec(), config=config)
        tracker = SimulationTracker(env, capture_snapshots=False)
        result = run_policy(env, tracker, policy, steps)
        return ScenarioResult(
            result["total_reward"], result["num_steps"], perf_counter() - start
        )
    finally:
        env.close()


def configure_worker_threads() -> None:
    """Set native thread limits before spawned workers import the simulator."""
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")


class SimulatorEvaluator:
    """Run each trial in processes because Gin configuration is process-global."""

    def __init__(self, executor: Executor) -> None:
        self._executor = executor

    def __call__(
        self, config: PolicyConfig, scenario_ids: tuple[str, ...], steps: int
    ) -> dict[str, ScenarioResult]:
        jobs = {
            self._executor.submit(
                _run_scenario, scenario_id, config, steps
            ): scenario_id
            for scenario_id in scenario_ids
        }
        results = {}
        for job in as_completed(jobs):
            scenario_id = jobs[job]
            try:
                results[scenario_id] = job.result()
            except Exception as exc:
                raise RuntimeError(
                    f"Simulator failed for {scenario_id}: {exc}"
                ) from exc
            print(
                f"  {scenario_id}: {results[scenario_id].total_steps} steps", flush=True
            )
        return results
