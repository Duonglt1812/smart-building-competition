"""Evaluate a trial's PolicyConfig through the starter kit simulator."""

from __future__ import annotations

import math
import os
import re
import traceback
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from inspect import signature
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from optimization.artifacts import write_json
from smart_buildings.baselines.g36_components import PolicyConfig
from smart_buildings.smart_control.simulator.randomized_arrival_departure_occupancy import (
    RandomizedArrivalDepartureOccupancy,
)

_OCCUPANCY_DEFAULT_SEED = signature(
    RandomizedArrivalDepartureOccupancy.__init__
).parameters["seed"].default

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
    action_sha256: str | None = None
    severe_regret_steps: int = 0


def train_scenarios() -> set[str]:
    import yaml

    with (TRAIN_ROOT.parent / "training_set.yaml").open(encoding="utf-8") as stream:
        manifest = yaml.safe_load(stream)
    return {f"{item['building']}/{item['weather']}" for item in manifest["scenarios"]}


def training_folders(scenario_ids: tuple[str, ...]) -> dict[str, Path]:
    unknown = set(scenario_ids) - train_scenarios()
    if unknown or not scenario_ids or len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError(f"Expected distinct Train scenario IDs. Unknown IDs: {sorted(unknown)}")
    return {scenario_id: TRAIN_ROOT / scenario_id for scenario_id in scenario_ids}


def _gin_file(gin: str, key: str) -> Path:
    value = re.search(rf"^{key}\s*=\s*(['\"][^\n]+?['\"])\s*(?:#.*)?$", gin, re.M)
    if value is None:
        raise ValueError(f"Missing {key} in generated Gin")
    raw = value[1][1:-1].replace("\\", "/")
    return (REPO_ROOT / raw).resolve()


def scenario_manifest(folders: dict[str, Path]) -> list[dict]:
    """Record the contents and independent RNG seeds of generated scenarios."""
    manifest = []
    weather_hashes = {}
    for scenario_id, folder in folders.items():
        gin = (folder / "config.gin").read_text(encoding="utf-8")
        convection = re.search(r"^StochasticConvectionSimulator\.seed\s*=\s*(\d+)\s*$", gin, re.M)
        occupancy_block = re.search(
            r"^randomized_occupancy/RandomizedArrivalDepartureOccupancy:\s*\n((?:[ \t]+[^\n]*\n)+)",
            gin, re.M,
        )
        occupancy = re.search(r"^[ \t]+seed\s*=\s*(\d+)\s*$", occupancy_block[1], re.M) if occupancy_block else None
        if not convection or not occupancy_block:
            raise ValueError(f"{scenario_id}: expected generated convection and occupancy settings")
        if occupancy is None and re.search(r"^[ \t]+seed\s*=", occupancy_block[1], re.M):
            raise ValueError(f"{scenario_id}: occupancy seed must be a nonnegative integer")
        if re.search(r"^\s*include\b", gin, re.M):
            raise ValueError(f"{scenario_id}: expected a self-contained generated Gin")
        for key, filename in (("floor_plan_filepath", "floor_plan.npy"), ("zone_map_filepath", "zone_map.npy")):
            if _gin_file(gin, key) != (folder / filename).resolve():
                raise ValueError(f"{scenario_id}: Gin {key} does not point inside the scenario folder")
        weather = _gin_file(gin, "weather_csv_path")
        if weather not in weather_hashes:
            weather_hashes[weather] = sha256(weather.read_bytes()).hexdigest()
        files = {"weather_csv": weather_hashes[weather]}
        for name in ("config.gin", "config.yaml", "floor_plan.npy", "zone_map.npy"):
            files[name] = sha256((folder / name).read_bytes()).hexdigest()
        manifest.append({
            "scenario_id": scenario_id,
            "building": folder.parent.name,
            "climate": folder.name.rsplit("_", 1)[0],
            "simulator_seeds": {
                "convection": int(convection[1]),
                "occupancy": int(occupancy[1]) if occupancy else _OCCUPANCY_DEFAULT_SEED,
            },
            "files_sha256": files,
        })
    return manifest


def _run_scenario(
    scenario_id: str, config: PolicyConfig, steps: int,
    folder: Path | None = None, result_path: Path | None = None,
) -> ScenarioResult:
    import numpy as np
    from smart_buildings.baselines.transfer_policy import TransferPolicy
    from smart_buildings.evaluate import (
        SimulationTracker,
        create_building_meta_data,
        load_hybrid_environment,
        run_policy,
    )

    folder = TRAIN_ROOT / scenario_id if folder is None else folder
    if steps <= 0:
        raise ValueError("Steps must be positive")
    start = perf_counter()
    env = None
    completed_steps = 0
    try:
        env = load_hybrid_environment(folder / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = create_building_meta_data(env, folder)
        policy = TransferPolicy(metadata, env.action_spec(), config=config)
        tracker = SimulationTracker(env, capture_snapshots=False)

        def checked_action(observation):
            action = policy.get_action(observation)
            discrete = np.asarray(action["discrete_action"])
            continuous = np.asarray(action["continuous_action"])
            if not np.isin(discrete, (0, 1)).all():
                raise ValueError(f"{scenario_id}: invalid discrete action")
            if not np.isfinite(continuous).all() or np.any(np.abs(continuous) > 1):
                raise ValueError(f"{scenario_id}: invalid continuous action")
            return action

        action_hash = sha256()
        step = tracker.step

        def tracked_step(action):
            nonlocal completed_steps
            for key in ("discrete_action", "continuous_action"):
                action_hash.update(action[key].tobytes())
            outcome = step(action)
            completed_steps += 1
            if not math.isfinite(outcome[1]):
                raise ValueError(f"{scenario_id}: nonfinite reward at step {completed_steps}")
            return outcome

        tracker.step = tracked_step
        result = run_policy(env, tracker, checked_action, steps)
        if result["num_steps"] != steps:
            raise ValueError(f"{scenario_id}: expected {steps} steps, got {result['num_steps']}")
        if not math.isfinite(result["total_reward"]):
            raise ValueError(f"{scenario_id}: nonfinite total reward")
        regret = [row["normalized_productivity_regret"] for row in tracker.reward_components]
        if not all(map(math.isfinite, regret)):
            raise ValueError(f"{scenario_id}: nonfinite productivity regret")
        metrics = ScenarioResult(
            result["total_reward"], result["num_steps"], perf_counter() - start,
            action_hash.hexdigest(), sum(value < -1 for value in regret),
        )
        if result_path is not None:
            write_json(result_path, {
                "scenario_id": scenario_id, **asdict(metrics),
                "loss": abs(metrics.total_reward / steps),
            })
        return metrics
    except (Exception, KeyboardInterrupt) as exc:
        if result_path is not None:
            write_json(result_path, {
                "scenario_id": scenario_id, "total_steps": completed_steps,
                "elapsed_seconds": perf_counter() - start, "error": str(exc),
                "traceback": traceback.format_exc(),
            })
        raise
    finally:
        if env is not None:
            env.close()


def configure_worker_threads() -> None:
    """Set native thread limits before spawned workers import the simulator."""
    for key in (
        "NUMEXPR_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")


@contextmanager
def make_executor(workers: int, scenarios: int):
    if workers <= 0 or scenarios <= 0:
        raise ValueError("Worker and scenario counts must be positive")
    configure_worker_threads()
    executor = ProcessPoolExecutor(
        max_workers=min(workers, scenarios, os.cpu_count() or 1), mp_context=get_context("spawn")
    )
    try:
        yield executor
    except KeyboardInterrupt:
        # Python 3.12 has no public ProcessPoolExecutor.terminate_workers().
        # Closing the pool with wait=True alone can leave simulations running
        # after Optuna has persisted the interrupted trial as FAIL.
        for process in list((executor._processes or {}).values()):
            if process.is_alive():
                process.terminate()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


class SimulatorEvaluator:
    """Run each trial in processes because Gin configuration is process-global."""

    def __init__(self, executor: Executor, folders: dict[str, Path]) -> None:
        self._executor = executor
        self._folders = folders
        self.manifest = scenario_manifest(folders)

    def __call__(
        self, config: PolicyConfig, scenario_ids: tuple[str, ...], steps: int,
        trial_dir: Path | None = None,
    ) -> dict[str, ScenarioResult]:
        if len(set(scenario_ids)) != len(scenario_ids) or set(scenario_ids) != self._folders.keys():
            raise ValueError("Requested scenarios do not match the simulator manifest")
        if trial_dir is not None:
            trial_dir = trial_dir / "scenarios"
            trial_dir.mkdir()
        jobs = {
            self._executor.submit(
                _run_scenario, scenario_id, config, steps, self._folders[scenario_id],
                trial_dir / f"{index:02d}.json" if trial_dir is not None else None,
            ): scenario_id
            for index, scenario_id in enumerate(scenario_ids)
        }
        results = {}
        failures = []
        try:
            for job in as_completed(jobs):
                scenario_id = jobs[job]
                try:
                    results[scenario_id] = job.result()
                    print(f"  {scenario_id}: {results[scenario_id].total_steps} steps", flush=True)
                except BrokenProcessPool:
                    raise
                except Exception as exc:
                    failures.append(RuntimeError(f"{scenario_id}: {exc}"))
        finally:
            for job in jobs:
                job.cancel()
        if failures:
            raise ExceptionGroup("Simulator scenario failures (see scenarios/*.json)", failures)
        return results
