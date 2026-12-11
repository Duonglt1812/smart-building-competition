"""Paired solo experiments using the unchanged official environment and reward.

Example: python solo_eval.py --phase screening --candidates s0 a b --steps 2016
Every run is fresh; existing output directories are rejected. No score cache.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import zipfile
from zoneinfo import ZoneInfo

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
os.environ.setdefault("MPLCONFIGDIR", str(Path("results/solo/mpl").resolve()))

ROOT = Path(__file__).resolve().parent
SCENARIOS = {
    "smoke": ["building_train_1/fairbanks_1", "building_train_1/phoenix_5"],
    "screening": ["building_train_1/fairbanks_1", "building_train_1/phoenix_5",
                  "building_train_2/denver_8", "building_train_2/singapore_1"],
    "holdout": ["building_train_4/fairbanks_4", "building_train_4/phoenix_8",
                "building_train_4/singapore_3"],
}


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted((ROOT / "smart_buildings/baselines").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def check_action(action, spec) -> None:
    """Check raw output, before official dtype conversion can hide invalid data."""
    import numpy as np
    for key in ("continuous_action", "discrete_action"):
        arr = np.asarray(action[key])
        expected = spec[key]
        if (arr.shape != expected.shape or arr.dtype != expected.dtype
                or not np.isfinite(arr).all()
                or np.any(arr < expected.low) or np.any(arr > expected.high)):
            raise ValueError(f"Invalid raw action: {key}, shape={arr.shape}, dtype={arr.dtype}")


def run_one(task: dict) -> dict:
    import numpy as np
    from smart_buildings.baselines.solo_policy import make_policy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    random.seed(task["seed"])
    np.random.seed(task["seed"])
    cfg_dir = ROOT / "smart_buildings/training_scenarios" / task["scenario"]
    started = time.perf_counter()
    env = load_hybrid_environment(cfg_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0  # identical to eval_parallel.py
    meta = create_building_meta_data(env, cfg_dir)
    spec = env.action_spec()
    policy = make_policy(meta, spec, task["candidate"])
    obs, _ = env.reset()
    initial_hash = hashlib.sha256(np.asarray(obs).tobytes()).hexdigest()
    policy.reset()
    action_ms, env_ms, rewards = [], [], []
    totals = np.zeros(3)
    max_dev = max_occ_dev = 0.0
    severe_zones, severe_occ_zones = {}, {}
    severe = severe_occ = occupied_zone_steps = 0
    for step in range(task["steps"]):
        t0 = time.perf_counter()
        action = policy.get_action(obs)
        action_ms.append((time.perf_counter() - t0) * 1000)
        check_action(action, spec)
        action = validate_action(action, spec)
        t0 = time.perf_counter()
        obs, reward, terminated, truncated, _ = env.step(action)
        env_ms.append((time.perf_counter() - t0) * 1000)
        info, response = env.get_reward_info_and_response()
        values = [reward, response.normalized_productivity_regret,
                  response.normalized_energy_cost, response.normalized_carbon_emission]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite reward component")
        rewards.append(float(reward))
        totals += values[1:]
        for zone_id, zone in info.zone_reward_infos.items():
            dev = max(0.0, zone.heating_setpoint_temperature - zone.zone_air_temperature,
                      zone.zone_air_temperature - zone.cooling_setpoint_temperature)
            if not np.isfinite(dev) or not np.isfinite(zone.zone_air_temperature):
                raise ValueError("Non-finite zone temperature")
            max_dev = max(max_dev, dev)
            severe += int(dev > 5.0)
            if dev > 5.0:
                severe_zones[zone_id] = max(dev, severe_zones.get(zone_id, 0.0))
            if zone.average_occupancy > 0:
                occupied_zone_steps += 1
                max_occ_dev = max(max_occ_dev, dev)
                severe_occ += int(dev > 5.0)
                if dev > 5.0:
                    severe_occ_zones[zone_id] = max(dev, severe_occ_zones.get(zone_id, 0.0))
        if (step + 1) % 288 == 0:
            print(f"{task['candidate']} {task['scenario']} {step + 1}/{task['steps']} "
                  f"loss={-np.mean(rewards):.7f}", flush=True)
        if terminated or truncated:
            break
    if len(rewards) != task["steps"]:
        raise RuntimeError(f"Early episode end at {len(rewards)} / {task['steps']}")
    row = {**task, "timestamp_vn": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
           "initial_observation_sha256": initial_hash,
           "scenario_config_sha256": hashlib.sha256((cfg_dir / "config.gin").read_bytes()).hexdigest(),
           "loss": float(-np.mean(rewards)),
           "comfort": float(totals[0] / len(rewards)),
           "energy": float(totals[1] / len(rewards)), "carbon": float(totals[2] / len(rewards)),
           "max_zone_deviation_k": max_dev, "max_occupied_zone_deviation_k": max_occ_dev,
           "severe_zone_steps": severe, "severe_occupied_zone_steps": severe_occ,
           "severe_zones_max_k": severe_zones, "severe_occupied_zones_max_k": severe_occ_zones,
           "occupied_zone_steps": occupied_zone_steps, "invalid_actions": 0,
           "action_mean_ms": float(np.mean(action_ms)), "action_p95_ms": float(np.percentile(action_ms, 95)),
           "env_steady_mean_ms": float(np.mean(env_ms[1:])),
           "runtime_s": time.perf_counter() - started,
           "flags": {"use_rls": policy.use_rls, "use_per_ahu_rls": policy.use_per_ahu_rls,
                     "use_economic_mpc": policy.use_economic_mpc},
           "policy_config": policy.cfg.to_dict(),
           "economic_config": policy._economic_planner.cfg.to_dict(),
           "solo_coast_checks": getattr(policy, "solo_coast_checks", 0),
           "solo_forecast_ready": getattr(policy, "solo_forecast_ready", 0),
           "solo_threshold_changes": getattr(policy, "solo_threshold_changes", 0),
           "kaggle_score": None}
    path = Path(task["out_dir"]) / task["candidate"] / task["scenario"] / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def aggregate(rows: list[dict]) -> dict:
    result = {}
    for candidate in sorted({r["candidate"] for r in rows}):
        selected = [r for r in rows if r["candidate"] == candidate]
        losses = sorted([r["loss"] for r in selected], reverse=True)
        tail = losses[:math.ceil(0.20 * len(losses))]
        mean, cvar = sum(losses) / len(losses), sum(tail) / len(tail)
        result[candidate] = {"mean_loss": mean, "cvar20": cvar, "J": mean + 0.25 * cvar,
                             "worst_scenario": max(selected, key=lambda r: r["loss"])["scenario"],
                             "max_occupied_zone_deviation_k": max(r["max_occupied_zone_deviation_k"] for r in selected),
                             "severe_occupied_zone_steps": sum(r["severe_occupied_zone_steps"] for r in selected)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=SCENARIOS, default="smoke")
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--candidates", nargs="+", choices=("s0", "a", "b", "h", "w"), default=["s0", "a", "b"])
    parser.add_argument("--steps", type=int, default=288)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17321)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = (args.out or Path("results/solo") / f"{args.phase}-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    if out.exists():
        raise FileExistsError(f"Fresh output directory required: {out}")
    out.mkdir(parents=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source = source_hash()
    scenarios = args.scenarios or SCENARIOS[args.phase]
    manifest = {"git_sha": sha, "source_sha256": source, "phase": args.phase,
                "scenarios": scenarios, "steps": args.steps, "seed": args.seed,
                "candidates": args.candidates, "python_version": os.sys.version,
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with zipfile.ZipFile(out / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as snapshot:
        for path in sorted((ROOT / "smart_buildings/baselines").glob("*.py")):
            snapshot.write(path, path.relative_to(ROOT))
        for name in ("solo_eval.py", "solo_package.py", "solo_report.py", "pyproject.toml"):
            snapshot.write(ROOT / name, name)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tasks = [{**manifest, "scenario": sc, "candidate": candidate, "out_dir": str(out)}
             for sc in scenarios for candidate in args.candidates]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        futures = [pool.submit(run_one, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"DONE {row['candidate']} {row['scenario']}: {row['loss']:.8f}, "
                  f"action={row['action_mean_ms']:.3f}ms, elapsed={row['runtime_s']:.1f}s", flush=True)
    for sc in scenarios:
        hashes = {r["initial_observation_sha256"] for r in rows if r["scenario"] == sc}
        if len(hashes) != 1:
            raise RuntimeError(f"Different initial observations: {sc}")
    report = aggregate(rows)
    (out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    columns = ["candidate", "scenario", "steps", "seed", "git_sha", "source_sha256", "loss",
               "comfort", "energy", "carbon", "max_occupied_zone_deviation_k", "severe_occupied_zone_steps",
               "action_mean_ms", "runtime_s", "kaggle_score"]
    with (out / "experiments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["candidate"], r["scenario"])))
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
