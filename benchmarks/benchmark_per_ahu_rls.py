"""Synthetic CPU benchmark of the real v3.1 bank (no simulator or Optuna).

Run from the repository root:
  python -m benchmarks.benchmark_per_ahu_rls --output results/v31-bank-benchmark.json
Use --check-budget to require all K/paths' median block means < 0.18 ms/step.
The JSON also reports per-call p95 and rollout-due steps, without hiding them
in the three-step cadence. Diagnostics/log serialization is excluded.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import platform
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from smart_buildings.baselines.online_sysid import PerAHUThermalBank


def synthetic_samples(k: int, steps: int, seed: int = 2026, *, sparse: bool = False) -> np.ndarray:
    """Precompute stable heterogeneous dynamics, idle, cold and mixed efforts."""
    rng = np.random.default_rng(seed)
    mean = np.full(k, 294.0)
    exchange = np.linspace(.002, .004, k)
    heat_gain = np.linspace(.08, .13, k)
    cool_gain = -np.linspace(.08, .14, k)
    samples = np.empty((steps, 6, k))
    for step in range(steps):
        oat = 293 + rng.uniform(-12, 12, k)
        heat = rng.uniform(.1, 1, k)
        cool = rng.uniform(.1, 1, k)
        # Include heat-only, cool-only, simultaneous heat/cool and idle.
        modes = rng.integers(0, 4, k)
        heat[modes == 0] = 0
        cool[modes == 1] = 0
        heat[modes == 3] = cool[modes == 3] = 0
        if 2400 <= step < 3264:  # 72 hours with the AHUs off.
            heat.fill(0)
            cool.fill(0)
        if sparse and k > 1:
            heat[k // 2:] = 0
            cool[k // 2:] = 0
        samples[step] = (mean - .8, mean + .8, mean, oat, heat, cool)
        mean += exchange * (oat - mean) + heat_gain * heat + cool_gain * cool
    return samples


def measure(k: int, samples: np.ndarray, repeats: int, mode: str, share: bool, workload: str) -> dict:
    block_means, all_calls, due_calls = [], [], []
    for repeat in range(repeats + 1):
        bank = PerAHUThermalBank(k, share_prior=share)
        for sample in samples[:400]:
            bank.update_all(*sample)
        calls, due = [], []
        for index, sample in enumerate(samples[400:]):
            predict = mode == "every_step" or (mode == "cadence_3" and index % 3 == 0)
            start = perf_counter_ns()
            if predict:
                bank.predict_ahu_leads(sample[0], sample[1], sample[3], 291., 296., 1.05)
            bank.update_all(*sample)
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            calls.append(elapsed_ms)
            if predict:
                due.append(elapsed_ms)
        if repeat:  # First entire block is a discarded warm-up.
            block_means.append(float(np.mean(calls)))
            all_calls.extend(calls)
            due_calls.extend(due)
    return {
        "K": k, "share_prior": share, "path": mode, "workload": workload,
        "median_ms_per_step": float(np.median(block_means)),
        "block_means_ms_per_step": block_means,
        "per_call_p95_ms": float(np.percentile(all_calls, 95)),
        "rollout_due_mean_ms": float(np.mean(due_calls)) if due_calls else None,
        "rollout_due_p95_ms": float(np.percentile(due_calls, 95)) if due_calls else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--ahu-counts", type=int, nargs="+", default=[1, 3, 9])
    parser.add_argument("--no-sharing", action="store_true")
    parser.add_argument("--workloads", nargs="+", choices=["mixed", "sparse"], default=["mixed", "sparse"])
    parser.add_argument("--check-budget", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1 or any(k < 1 for k in args.ahu_counts):
        parser.error("steps, repeats and AHU counts must be positive")
    rows = []
    for k in args.ahu_counts:
        for workload in args.workloads:
            samples = synthetic_samples(k, args.steps + 400, sparse=workload == "sparse")
            for mode in ("update_only", "cadence_3", "every_step"):
                row = measure(k, samples, args.repeats, mode, not args.no_sharing, workload)
                rows.append(row)
                print(f"K={k} {workload} {mode}: {row['median_ms_per_step']:.5f} ms/step, "
                      f"p95={row['per_call_p95_ms']:.5f} ms", flush=True)
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    source_files = ["smart_buildings/baselines/online_sysid.py",
                    "benchmarks/benchmark_per_ahu_rls.py"]
    report = {
        "python": platform.python_version(), "numpy": np.__version__,
        "platform": platform.platform(), "processor": platform.processor(),
        "execution_commit": commit, "command": sys.argv,
        "source_sha256_lf": {
            name: sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in source_files
        },
        "steps_per_block": args.steps,
        "measured_blocks": args.repeats, "discarded_warmup_blocks": 1,
        "budget_ms_per_step": .18, "kind": "synthetic bank; not whole-policy or score validation",
        "rows": rows,
    }
    report["budget_passed"] = all(row["median_ms_per_step"] < .18 for row in rows)
    report["cadence_budget_passed"] = all(
        row["median_ms_per_step"] < .18 for row in rows if row["path"] != "every_step"
    )
    report["every_step_stress_passed"] = all(
        row["median_ms_per_step"] < .18 for row in rows if row["path"] == "every_step"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.check_budget and not report["budget_passed"]:
        raise SystemExit("Bank latency budget exceeded; see the measured report")


if __name__ == "__main__":
    main()
