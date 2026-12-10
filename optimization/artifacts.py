"""Atomic, portable exports for Optuna studies and scenario results."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import optuna

FORMAT_VERSION = 1


def fingerprint(data: dict) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


@contextmanager
def _atomic_text(path: Path):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    with _atomic_text(path) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: Iterable[dict], fields: list[str]) -> None:
    with _atomic_text(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def open_storage(output: Path) -> optuna.storages.RDBStorage:
    import optuna
    from sqlalchemy.engine import URL

    url = URL.create("sqlite", database=str(output.resolve() / "study.sqlite3"))
    return optuna.storages.RDBStorage(url=url.render_as_string())


@contextmanager
def study_storage(output: Path):
    storage = open_storage(output)
    try:
        yield storage
    finally:
        storage.remove_session()
        storage.engine.dispose()


def best_trial(data: dict) -> dict | None:
    return next((row for row in data["trials"] if row["number"] == data["best_trial"]), None)


def scenario_records(trial_dir: Path) -> dict[str, dict]:
    """Read worker results that were persisted before an interruption."""
    records = {}
    for path in sorted((trial_dir / "scenarios").glob("*.json")):
        record = read_json(path)
        records[record.pop("scenario_id")] = record
    return records


def trial_record(trial: optuna.trial.FrozenTrial, settings: dict) -> dict:
    attrs = trial.user_attrs
    return {
        "number": trial.number,
        "state": trial.state.name,
        "sampler": settings["sampler"],
        "params": trial.params,
        "started_at": trial.datetime_start.isoformat() if trial.datetime_start else None,
        "completed_at": (
            trial.datetime_complete.isoformat() if trial.datetime_complete else None
        ),
        "objective": trial.value,
        **attrs,
        "elapsed_seconds": attrs.get(
            "elapsed_seconds", trial.duration.total_seconds() if trial.duration else None
        ),
    }


def snapshot(study: optuna.Study) -> dict:
    from optuna.trial import TrialState

    settings = study.user_attrs["settings"]
    trials = study.get_trials(deepcopy=False)
    complete = [trial for trial in trials if trial.state == TrialState.COMPLETE]
    best = min(complete, key=lambda trial: (trial.value, trial.number), default=None)
    return {
        "study_name": study.study_name,
        "settings": settings,
        "best_trial": best.number if best is not None else None,
        "trials": [trial_record(trial, settings) for trial in trials],
    }


def load_snapshot(path: Path) -> dict:
    """Read SQLite for live results, or an atomic study.json handed off by TV2."""
    if path.is_dir():
        import optuna

        if not (path / "study.sqlite3").is_file():
            raise ValueError(f"No study.sqlite3 in {path}")
        with study_storage(path) as storage:
            names = optuna.study.get_all_study_names(storage)
            if len(names) != 1:
                raise ValueError(f"Expected a single study in {path}")
            study = optuna.load_study(study_name=names[0], storage=storage)
            settings = study.user_attrs.get("settings", {})
            if settings.get("format_version") != FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported study format")
            data = snapshot(study)
    else:
        data = read_json(path)
    settings = data.get("settings", {})
    if settings.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported study format")
    if fingerprint(settings["experiment"]) != settings["experiment_sha256"]:
        raise ValueError(f"{path}: invalid experiment fingerprint")
    return data


def _csv_row(trial: dict, settings: dict) -> dict:
    metrics = trial.get("metrics", {})
    scenarios = metrics.get("scenarios") or trial.get("scenario_progress", {})
    return {
        **{key: trial.get(key) for key in (
            "number", "state", "sampler", "objective", "started_at",
            "completed_at", "elapsed_seconds", "is_default_config", "error", "traceback", "proposal_seed"
        )},
        "mean_loss": metrics.get("mean_loss"),
        "cvar_20": metrics.get("cvar_20"),
        "severe_regret_steps": metrics.get("severe_regret_steps"),
        "total_steps": sum(row["total_steps"] for row in scenarios.values())
        if scenarios else None,
        "sampler_seed": settings["sampler_seed"],
        "experiment_sha256": settings["experiment_sha256"],
        "baseline_sha": settings["experiment"].get("baseline_sha"),
        "evaluation_source_sha256": settings["experiment"].get("evaluation_source_sha256"),
        "steps": settings["experiment"]["steps"],
        "scenario_manifest": json.dumps(settings["experiment"]["scenario_manifest"]),
        "config": json.dumps(trial.get("config")),
        "scenarios": json.dumps(scenarios),
        **{f"param_{spec['name']}": trial["params"].get(spec["name"])
           for spec in settings["experiment"]["search_space"]},
    }


def export_study(study: optuna.Study, output: Path, latest: int | None = None) -> None:
    data = snapshot(study)
    settings = data["settings"]
    rows = []
    for trial in data["trials"]:
        if trial["state"] not in ("WAITING", "RUNNING"):
            path = output / f"trial_{trial['number']:04d}"
            path.mkdir(exist_ok=True)
            if trial["state"] == "FAIL":
                try:
                    disk_progress = scenario_records(path)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                    disk_progress = {}
                if disk_progress:
                    trial["scenario_progress"] = disk_progress
            result_path = path / "result.json"
            if trial["number"] == latest or not result_path.exists():
                write_json(result_path, {**trial, "settings": settings})
        rows.append(_csv_row(trial, settings))
    fields = list(_csv_row({"params": {}}, settings))
    write_csv(output / "trials.csv", rows, fields)
    best = best_trial(data)
    if best is not None:
        write_json(output / "best_config.json", best["config"])
    write_json(output / "study.json", data)
