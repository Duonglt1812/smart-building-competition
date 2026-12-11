"""Compare measured solo runs with a matched baseline, never estimate Kaggle."""
import argparse
import csv
import json
from pathlib import Path

from solo_eval import aggregate


def compare(paths: list[Path]) -> tuple[list[dict], dict]:
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for directory in paths for p in directory.glob("*/building*/*/summary.json")]
    unique = {(r["candidate"], r["scenario"]): r for r in rows}
    if len(unique) != len(rows):
        raise ValueError("Duplicate candidate/scenario; compare one matching horizon at a time")
    base = {r["scenario"]: r for r in rows if r["candidate"] == "s0"}
    if not base:
        raise ValueError("A measured s0 baseline is required")
    for candidate in {r["candidate"] for r in rows}:
        group = [r for r in rows if r["candidate"] == candidate]
        if {r["scenario"] for r in group} != set(base):
            raise ValueError(f"Unmatched scenario set: {candidate}")
        for row in group:
            baseline = base[row["scenario"]]
            for key in ("steps", "seed", "initial_observation_sha256", "scenario_config_sha256", "flags"):
                if row[key] != baseline[key]:
                    raise ValueError(f"Unmatched {key}: {candidate} {row['scenario']}")
    report = aggregate(rows)
    for candidate, stats in report.items():
        group = [r for r in rows if r["candidate"] == candidate]
        stats["improvement_percent"] = 100 * (1 - stats["mean_loss"] / report["s0"]["mean_loss"])
        stats["comfort_loss"] = -sum(r["comfort"] for r in group) / len(group)
        stats["energy"] = sum(r["energy"] for r in group) / len(group)
        stats["carbon"] = sum(r["carbon"] for r in group) / len(group)
        stats["action_mean_ms"] = sum(r["action_mean_ms"] for r in group) / len(group)
        # Per-scenario checks avoid hiding comfort damage in an aggregate.
        stats["comfort_guard"] = all(
            r["severe_occupied_zone_steps"] <= base[r["scenario"]]["severe_occupied_zone_steps"]
            and r["severe_zone_steps"] <= base[r["scenario"]]["severe_zone_steps"]
            and (r["max_zone_deviation_k"] <= 5.0
                 or r["max_zone_deviation_k"] <= base[r["scenario"]]["max_zone_deviation_k"] + 1e-6)
            and (r["max_occupied_zone_deviation_k"] <= 5.0
                 or r["max_occupied_zone_deviation_k"] <= base[r["scenario"]]["max_occupied_zone_deviation_k"] + 1e-6)
            for r in group)
        # New runs also retain zone identities, rather than relying on counts.
        for row in group:
            baseline = base[row["scenario"]]
            for key in ("severe_zones_max_k", "severe_occupied_zones_max_k"):
                if key in row and key in baseline:
                    stats["comfort_guard"] &= all(
                        zone in baseline[key] and deviation <= baseline[key][zone] + 1e-6
                        for zone, deviation in row[key].items())
        stats["passes_screen"] = (stats["improvement_percent"] >= 1.0
                                   and stats["J"] <= report["s0"]["J"]
                                   and stats["comfort_guard"])
    return rows, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows, report = compare(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out / "experiments.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ["candidate", "scenario", "steps", "seed", "git_sha", "source_sha256", "loss",
                   "comfort", "energy", "carbon", "max_occupied_zone_deviation_k", "severe_occupied_zone_steps",
                   "action_mean_ms", "runtime_s", "kaggle_score"]
        writer = csv.DictWriter(handle, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["candidate"], r["scenario"])))
    print(json.dumps(report, indent=2))
