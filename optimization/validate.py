"""Evaluate a handed-off v2.3 PolicyConfig on a full Train or Holdout split."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from optimization import artifacts, simulator_eval
from optimization.optuna_search import _git_provenance, load_config, score_results


def _scenario_content_signature(folder: Path) -> tuple[str, str, str]:
    gin = (folder / "config.gin").read_text(encoding="utf-8")
    weather_path = simulator_eval._gin_file(gin, "weather_csv_path")
    return (
        artifacts.sha256((folder / "floor_plan.npy").read_bytes()).hexdigest(),
        artifacts.sha256((folder / "zone_map.npy").read_bytes()).hexdigest(),
        artifacts.sha256(weather_path.read_bytes()).hexdigest(),
    )


def holdout_folders(path: Path) -> dict[str, Path]:
    entries = artifacts.read_json(path)["scenarios"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a non-empty list of scenario entries in the TV3 Holdout manifest")
    train_ids = simulator_eval.train_scenarios()
    train_root = simulator_eval.TRAIN_ROOT.resolve()
    train_signatures = {
        _scenario_content_signature(folder)
        for folder in simulator_eval.training_folders(tuple(sorted(train_ids))).values()
        if (folder / "config.gin").is_file()
    }
    folders = {}
    for entry in entries:
        scenario_id = entry["scenario_id"]
        folder = (path.resolve().parent / entry["directory"]).resolve()
        if (
            not scenario_id or scenario_id in folders or scenario_id in train_ids
            or folder == train_root or folder.is_relative_to(train_root)
            or folder in folders.values()
        ):
            raise ValueError(f"Duplicate or Train scenario in Holdout: {scenario_id}")
        if (folder / "config.gin").is_file() and _scenario_content_signature(folder) in train_signatures:
            raise ValueError(f"Duplicate or Train scenario in Holdout: {scenario_id}")
        folders[scenario_id] = folder
    return folders


def validate(config_path: Path, split: str, output: Path, workers: int, steps: int,
             holdout_manifest: Path | None = None) -> dict:
    if steps <= 0:
        raise ValueError("Steps must be positive")
    config = load_config(artifacts.read_json(config_path))
    if split == "train" and holdout_manifest is None:
        folders = simulator_eval.training_folders(tuple(sorted(simulator_eval.train_scenarios())))
    elif split == "holdout" and holdout_manifest is not None:
        folders = holdout_folders(holdout_manifest)
    else:
        raise ValueError("Provide --holdout-manifest only with --split holdout")
    with simulator_eval.make_executor(workers, len(folders)) as executor:
        evaluator = simulator_eval.SimulatorEvaluator(executor, folders)
        output.mkdir(parents=True, exist_ok=False)
        request = {
            "split": split,
            "steps": steps,
            "config": asdict(config),
            "config_sha256": artifacts.fingerprint(config.to_dict()),
            "scenario_manifest": evaluator.manifest,
            **_git_provenance(),
        }
        artifacts.write_json(output / "validation_request.json", request)
        start = perf_counter()
        results = evaluator(config, tuple(folders), steps, output)
        summary = {
            **request, **score_results(results, tuple(folders), steps),
            "wall_seconds": perf_counter() - start,
            "severe_regret_steps": sum(row.severe_regret_steps for row in results.values()),
        }
        artifacts.write_json(output / "validation.json", summary)
        rows = [{"scenario_id": sid, **row} for sid, row in summary["scenarios"].items()]
        artifacts.write_csv(output / "scenarios.csv", rows, list(rows[0]))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Full PolicyConfig JSON from Top-8 or best_config.json")
    parser.add_argument("--split", choices=("train", "holdout"), required=True)
    parser.add_argument("--holdout-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this config and split")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8640)
    args = parser.parse_args(argv)
    try:
        summary = validate(args.config, args.split, args.output, args.workers, args.steps, args.holdout_manifest)
    except (ExceptionGroup, OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{args.split}: {len(summary['scenarios'])} scenarios, "
          f"mean loss={summary['mean_loss']:.9g}, CVaR20={summary['cvar_20']:.9g}, "
          f"severe regret steps={summary['severe_regret_steps']}")


if __name__ == "__main__":
    main()

