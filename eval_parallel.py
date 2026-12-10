#!/usr/bin/env python3
"""Parallel scenario evaluator compatible with score_leaderboard.py."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _env_key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _configure_worker_env() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
    os.environ["WRAPT_DISABLE_EXTENSIONS"] = "true"
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def _scenario_grid_size(cfg_dir: Path) -> int:
    fp = cfg_dir / "floor_plan.npy"
    if not fp.exists():
        return 0
    import numpy as np

    return int(np.load(fp, mmap_mode="r").size)


def _run_scenario(
    args: tuple[str, str, str, int, bool, int, str | None]
) -> tuple[str, str, float, int, float, bool]:
    _configure_worker_env()
    cfg_dir_str, results_dir_str, policy_key, num_steps, force, log_every, config_json_str = args
    cfg_dir = Path(cfg_dir_str)
    results_dir = Path(results_dir_str)
    scenario_key = f"{cfg_dir.parent.name}/{cfg_dir.name}"
    scenario_results_dir = results_dir / cfg_dir.parent.name / cfg_dir.name
    summary_path = scenario_results_dir / policy_key / "summary.json"

    if not force and summary_path.exists():
        with open(summary_path) as f:
            existing = json.load(f)
        if int(existing.get("total_steps", -1)) == num_steps:
            return (
                scenario_key,
                policy_key,
                float(existing["total_reward"]),
                num_steps,
                0.0,
                True,
            )

    import numpy as np

    from smart_buildings.evaluate import (
        POLICY_MAP,
        SimulationTracker,
        create_building_meta_data,
        get_policy_action,
        get_policy_name,
        initialize_policy,
        load_hybrid_environment,
        save_charts,
        save_data,
        validate_action,
    )

    t0 = time.time()
    env = load_hybrid_environment(cfg_dir / "config.gin")
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    building_meta_data = create_building_meta_data(env, cfg_dir)
    action_spec = env.action_spec()
    if config_json_str is not None:
        if policy_key != "transfer":
            raise ValueError("--config is only supported with policy='transfer'")
        from smart_buildings.baselines.g36_components import PolicyConfig
        from smart_buildings.baselines.transfer_policy import TransferPolicy

        cfg_data = json.loads(Path(config_json_str).read_text(encoding="utf-8"))
        policy = TransferPolicy(
            building_meta_data, action_spec, config=PolicyConfig.from_dict(cfg_data)
        )
    else:
        policy = initialize_policy(POLICY_MAP[policy_key], building_meta_data, action_spec)
    policy_name = get_policy_name(policy, policy_key)

    tracker.reset()
    obs = tracker.last_obs
    step_times: list[float] = []
    for step_idx in range(1, num_steps + 1):
        raw_action = get_policy_action(policy, obs)
        action = validate_action(raw_action, action_spec)
        t_step = time.time()
        obs, _, terminated, truncated, _ = tracker.step(action)
        step_times.append(time.time() - t_step)

        if log_every > 0 and step_idx % log_every == 0 and step_idx < num_steps:
            # Measure steady-state speed excluding step 1 JIT compile so ETA stays realistic.
            recent = step_times[1:] if len(step_times) > 1 else step_times
            sps = float(np.mean(recent))
            eta_min = (num_steps - step_idx) * sps / 60.0
            print(
                f"  ... {scenario_key:30s} | {policy_key:10s} | "
                f"step {step_idx:4d}/{num_steps} ({sps:.3f}s/step, ETA {eta_min:4.1f}m)",
                flush=True,
            )

        if terminated or truncated:
            break

    save_charts(tracker, scenario_results_dir, policy_name)
    summary = save_data(tracker, scenario_results_dir, policy_name)
    summary.update(
        {
            "seconds_per_step": float(np.mean(step_times)) if step_times else 0.0,
            "n_discrete_action": building_meta_data["n_discrete_action"],
            "n_continuous_action": building_meta_data["n_continuous_action"],
            "num_zone_temp_features": len(building_meta_data["zone_temp_indices"]),
            "num_ahus": len(building_meta_data["ahu_zone_assignments"]),
        }
    )
    out_summary = scenario_results_dir / policy_name / "summary.json"
    with open(out_summary, "w") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - t0
    return (
        scenario_key,
        policy_key,
        float(summary["total_reward"]),
        int(summary["total_steps"]),
        elapsed,
        False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=None, help="Single policy key in POLICY_MAP")
    parser.add_argument("--policies", nargs="+", default=None, help="Policy keys in POLICY_MAP")
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=Path("smart_buildings/training_scenarios"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/v1_8640"),
    )
    parser.add_argument("--buildings", nargs="*", default=None)
    parser.add_argument("--weathers", nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--config", type=Path, default=None, help="Optional PolicyConfig JSON path for transfer policy")
    parser.add_argument("--log-every", type=int, default=1000, help="Worker progress log interval in steps")
    parser.add_argument("--force", action="store_true", help="Re-run even if summary.json exists")
    args = parser.parse_args()

    from smart_buildings.evaluate import POLICY_MAP, resolve_config_dirs, write_comparison_json

    policy_keys = args.policies or ([args.policy] if args.policy else ["transfer"])
    for pk in policy_keys:
        if pk not in POLICY_MAP:
            raise ValueError(f"Unknown policy '{pk}'. Options: {sorted(POLICY_MAP)}")

    config_dirs = resolve_config_dirs(
        scenarios_dir=args.scenarios_dir,
        buildings=args.buildings,
        weathers=args.weathers,
        generate_scenarios=False,
    )
    if not config_dirs:
        raise RuntimeError(f"No scenarios matched under {args.scenarios_dir}")

    # Schedule largest floor plans first to avoid a slow single-worker tail at the end.
    config_dirs = sorted(config_dirs, key=lambda d: (-_scenario_grid_size(d), str(d)))
    args.results_dir.mkdir(parents=True, exist_ok=True)

    # Warm Matplotlib font cache in parent once before parallel workers render charts.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure()
    plt.close()

    config_str = str(args.config.resolve()) if args.config is not None else None
    tasks = [
        (str(d), str(args.results_dir), pk, args.steps, args.force, args.log_every, config_str)
        for d in config_dirs
        for pk in policy_keys
    ]
    print(
        f"Running policies={policy_keys} across {len(config_dirs)} scenario(s) "
        f"({args.steps} steps, workers={args.workers}, log_every={args.log_every}) -> {args.results_dir}",
        flush=True,
    )

    t_all = time.time()
    records: list[tuple[str, str, float, int]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_scenario, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            sc, pk, rew, steps, dt, cached = fut.result()
            mae = abs(rew / steps) if steps else 0.0
            tag = "cached" if cached else f"{dt:6.1f}s"
            records.append((sc, pk, rew, steps))
            print(
                f"[{idx:2d}/{len(tasks)}] {sc:30s} | {pk:12s} | total={rew:9.2f} | mae={mae:.5f} | {tag}",
                flush=True,
            )

    for d in config_dirs:
        sc_res_dir = args.results_dir / d.parent.name / d.name
        summaries = {}
        for p_dir in sorted(sc_res_dir.iterdir()):
            sp = p_dir / "summary.json"
            if p_dir.is_dir() and sp.exists():
                summaries[p_dir.name] = json.load(open(sp))
        if summaries:
            write_comparison_json(sc_res_dir, summaries)

    print(f"\nCompleted {len(records)} run(s) in {time.time() - t_all:.1f}s")
    for pk in policy_keys:
        vals = [abs(r / s) for _, p, r, s in records if p == pk and s]
        print(f"  {pk:14s} Mean MAE ({args.steps} steps): {sum(vals) / len(vals):.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
