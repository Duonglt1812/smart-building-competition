"""Inspect Optuna studies, export diverse candidates, and plot measured results."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from optimization.artifacts import best_trial, fingerprint, load_snapshot, write_csv, write_json


def load_matching_studies(paths: Sequence[Path]) -> list[dict]:
    studies = [load_snapshot(path) for path in paths]
    if len({study["settings"]["experiment_sha256"] for study in studies}) != 1:
        raise ValueError("Studies must share the same experiment fingerprint and horizon")
    identities = [_study_label(study) for study in studies]
    if len(identities) != len(set(identities)):
        raise ValueError("Each study must have a distinct sampler and seed")
    return studies


def _study_label(study: dict) -> str:
    settings = study["settings"]
    return f"{settings['sampler']}_seed{settings['sampler_seed']}"


def complete_trials(studies: Sequence[dict]) -> list[dict]:
    return [
        {**trial, "study_name": study["study_name"], "study_label": _study_label(study),
         "sampler_seed": study["settings"]["sampler_seed"]}
        for study in studies
        for trial in study["trials"]
        if trial["state"] == "COMPLETE"
    ]


def _trial_severe_steps(trial: dict) -> int:
    metrics = trial.get("metrics") or {}
    if "severe_regret_steps" in metrics and metrics["severe_regret_steps"] is not None:
        return int(metrics["severe_regret_steps"])
    scenarios = metrics.get("scenarios") or {}
    return sum(int(row.get("severe_regret_steps", 0)) for row in scenarios.values())


def _select_from_pool(
    pool: list[dict],
    selected: list[dict],
    limit: int,
    distance,
    thresholds: tuple[float, ...],
) -> None:
    for threshold in thresholds:
        for trial in pool:
            if len(selected) >= limit:
                return
            if trial not in selected and all(distance(trial, prev) >= threshold for prev in selected):
                selected.append(trial)


def select_top(studies: Sequence[dict], limit: int = 8) -> list[dict]:
    if limit <= 0:
        return []
    experiment = studies[0]["settings"]["experiment"]
    default = experiment["default_config"]
    specs = [spec for spec in experiment["search_space"] if spec["high"] > spec["low"]]
    unique = {}
    all_complete = complete_trials(studies)
    baseline_row = min((row for row in all_complete if row.get("is_default_config")), key=_rank_key, default=None)
    for trial in sorted(all_complete, key=_rank_key):
        if trial["config"] != default:
            unique.setdefault(fingerprint(trial["config"]), trial)
    ranked = list(unique.values())
    if not ranked:
        return []

    zero_cliff = [row for row in ranked if _trial_severe_steps(row) == 0]
    baseline_obj = baseline_row["objective"] if baseline_row is not None else math.inf
    safe_pool = [row for row in zero_cliff if row["objective"] <= baseline_obj]
    primary_pool = safe_pool or zero_cliff or ranked

    selected = primary_pool[:1]
    if limit >= 2:
        other = next((row for row in primary_pool if row["sampler"] != selected[0]["sampler"]), None)
        if other is not None:
            selected.append(other)

    def distance(left, right):
        return math.sqrt(statistics.mean(
            ((left["params"][spec["name"]] - right["params"][spec["name"]])
             / (spec["high"] - spec["low"])) ** 2 for spec in specs
        ))

    if safe_pool:
        quality_cap = min(baseline_obj, safe_pool[0]["objective"] * 1.15)
        diverse_pool = [row for row in safe_pool if row["objective"] <= quality_cap]
        _select_from_pool(diverse_pool, selected, limit, distance, (0.15,))
        _select_from_pool(safe_pool, selected, limit, distance, (0.0,))
    if len(selected) < limit and zero_cliff:
        _select_from_pool(zero_cliff, selected, limit, distance, (0.15, 0.0))
    if len(selected) < limit:
        cliff_fallback = sorted(
            [row for row in ranked if _trial_severe_steps(row) > 0],
            key=lambda row: (_trial_severe_steps(row), _rank_key(row)),
        )
        _select_from_pool(cliff_fallback, selected, limit, distance, (0.0,))
    return sorted(selected[:limit], key=lambda row: (_trial_severe_steps(row) > 0, _rank_key(row)))


def _rank_key(trial: dict) -> tuple:
    return trial["objective"], trial["sampler"], trial["sampler_seed"], trial["number"]


def _ranking_row(rank: int, trial: dict) -> dict:
    return {
        "rank": rank, "sampler": trial["sampler"], "trial_number": trial["number"],
        "objective": trial["objective"], "mean_loss": trial["metrics"]["mean_loss"],
        "cvar_20": trial["metrics"]["cvar_20"], "severe_regret_steps": _trial_severe_steps(trial),
        "sampler_seed": trial["sampler_seed"],
    }


def _ranking_rows(trials: Sequence[dict]) -> list[dict]:
    return [_ranking_row(index, trial) for index, trial in enumerate(trials, 1)]


def export_top(studies: Sequence[dict], output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    settings = studies[0]["settings"]
    experiment = settings["experiment"]
    candidates = select_top(studies)
    ranked = _ranking_rows(candidates)
    configs = output / "configs"
    configs.mkdir(exist_ok=True)
    for stale in configs.glob("*.json"):
        stale.unlink()
    for row, trial in zip(ranked, candidates, strict=True):
        filename = f"{row['sampler']}_seed{row['sampler_seed']}_{row['trial_number']:04d}.json"
        row["config_file"] = f"configs/{filename}"
        write_json(configs / filename, trial["config"])
    baseline = min(
        (row for row in complete_trials(studies) if row.get("is_default_config")),
        key=_rank_key,
        default=None,
    )
    write_json(output / "baseline_config.json", experiment["default_config"])
    data = {
        "experiment_sha256": settings["experiment_sha256"],
        "experiment": experiment,
        "sources": [
            {"study_name": study["study_name"], "settings": study["settings"]}
            for study in studies
        ],
        "baseline": {"config_file": "baseline_config.json", "trial": baseline},
        "candidates": [{**row, "trial": trial} for row, trial in zip(ranked, candidates, strict=True)],
    }
    write_json(output / "top8.json", data)
    fields = [
        "rank", "sampler", "trial_number", "objective", "mean_loss",
        "cvar_20", "severe_regret_steps", "sampler_seed", "config_file",
    ]
    write_csv(output / "ranking.csv", ranked, fields)
    return data


def _importance(study: dict, rows: list[dict]) -> list[dict]:
    if len(rows) < 20 or len({row["objective"] for row in rows}) < 5:
        return []
    import optuna
    distributions = {}
    for spec in study["settings"]["experiment"]["search_space"]:
        if spec["kind"] == "int":
            distribution = optuna.distributions.IntDistribution(int(spec["low"]), int(spec["high"]))
        else:
            distribution = optuna.distributions.FloatDistribution(spec["low"], spec["high"])
        distributions[spec["name"]] = distribution
    synthetic = optuna.create_study()
    synthetic.add_trials([
        optuna.trial.create_trial(value=row["objective"], params=row["params"], distributions=distributions)
        for row in rows
    ])
    evaluator = optuna.importance.FanovaImportanceEvaluator(seed=42)
    try:
        importance = optuna.importance.get_param_importances(synthetic, evaluator=evaluator)
    except (RuntimeError, ValueError, ZeroDivisionError) as exc:
        print(f"{study['settings']['sampler']}: fANOVA unavailable ({exc})")
        return []
    return [{"sampler": _study_label(study), "parameter": name, "importance": weight}
            for name, weight in importance.items()]


def plot_results(studies: Sequence[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    trials = complete_trials(studies)
    if not trials:
        raise ValueError("At least one COMPLETE trial is required for plots")
    experiment = studies[0]["settings"]["experiment"]
    manifest = {row["scenario_id"]: row for row in experiment["scenario_manifest"]}
    groups = {_study_label(study): [] for study in studies}
    history = []
    scenarios = []
    climates = []
    importance = []
    comparison = []
    for study in studies:
        sampler = _study_label(study)
        best = math.inf
        elapsed = 0.0
        rows = groups[sampler]
        for trial in study["trials"]:
            elapsed += trial.get("elapsed_seconds") or 0
            if trial["state"] != "COMPLETE":
                continue
            metrics = trial["metrics"]
            best = min(best, trial["objective"])
            row = {
                "sampler": sampler, "trial_number": trial["number"], "completed": len(rows) + 1,
                "cumulative_trial_seconds": elapsed, "objective": trial["objective"],
                "best_so_far": best, "mean_loss": metrics["mean_loss"], "cvar_20": metrics["cvar_20"],
            }
            rows.append(row)
            history.append(row)
            per_climate = {}
            for scenario_id, detail in metrics["scenarios"].items():
                climate = manifest[scenario_id].get("climate", scenario_id)
                scenarios.append({
                    "sampler": sampler, "trial_number": trial["number"], "scenario_id": scenario_id,
                    "climate": climate, "loss": detail["loss"], "steps": detail["total_steps"],
                })
                per_climate.setdefault(climate, []).append(detail["loss"])
            for climate, losses in sorted(per_climate.items()):
                climates.append({
                    "sampler": sampler, "trial_number": trial["number"], "climate": climate,
                    "mean_loss": statistics.mean(losses), "scenarios": len(losses),
                })
        importance.extend(_importance(study, [row for row in trials if row["study_label"] == sampler]))
        if rows:
            trial = min(rows, key=lambda row: (row["objective"], row["trial_number"]))
            comparison.append({
                "sampler": sampler, "complete_trials": len(rows), "trial_seconds": elapsed,
                "best_trial": trial["trial_number"], "objective": trial["objective"],
                "mean_loss": trial["mean_loss"], "cvar_20": trial["cvar_20"],
            })

    def save_data(name: str, rows: list[dict], fields: list[str] | None = None):
        write_csv(output / f"{name}.csv", rows, fields or list(rows[0]))

    def save_plot(name: str, figure):
        figure.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(figure)

    save_data("history", history)
    save_data("sampler_comparison", comparison)
    save_data("scenario_losses", scenarios)
    save_data("climate_losses", climates)
    figure, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, layout="constrained")
    for sampler, rows in groups.items():
        if not rows:
            continue
        x = [row["completed"] for row in rows]
        axes[0].plot(x, [row["objective"] for row in rows], ".", label=sampler.upper())
        axes[1].step(x, [row["best_so_far"] for row in rows], where="post", label=sampler.upper())
        axes[2].plot(x, [row["mean_loss"] for row in rows], label=f"{sampler.upper()} mean")
        axes[2].plot(x, [row["cvar_20"] for row in rows], "--", label=f"{sampler.upper()} CVaR20")
    for axis, label in zip(axes, ["Objective", "Best-so-far objective", "Scenario loss"], strict=True):
        axis.set_ylabel(label)
        axis.legend()
        axis.grid(alpha=0.2)
    axes[2].set_xlabel("Completed trials per sampler")
    save_plot("history", figure)

    figure, axis = plt.subplots(figsize=(8, 4))
    for sampler, rows in groups.items():
        if rows:
            axis.step([row["cumulative_trial_seconds"] / 3600 for row in rows],
                      [row["best_so_far"] for row in rows], where="post", label=sampler.upper())
    axis.set(xlabel="Cumulative trial time (hours)", ylabel="Best-so-far objective")
    axis.legend()
    save_plot("sampler_comparison", figure)

    baseline = min((row for row in trials if row.get("is_default_config")), key=_rank_key, default=None)
    best = min(trials, key=_rank_key)
    reference = []
    for title, trial in (("Baseline", baseline), ("Best", best)):
        if trial is not None:
            reference.extend(
                {"config": title, **_ranking_row(0, trial), "scenario_id": sid,
                 "climate": manifest[sid].get("climate", sid), "loss": detail["loss"]}
                for sid, detail in trial["metrics"]["scenarios"].items()
            )
    save_data("baseline_vs_best", reference)
    for dimension in ("scenario_id", "climate"):
        labels = list(dict.fromkeys(row[dimension] for row in reference))
        figure, axis = plt.subplots(figsize=(max(8, len(labels) * 0.85), 4))
        for series, offset in (("Baseline", -0.18), ("Best", 0.18)):
            rows = [row for row in reference if row["config"] == series]
            if rows:
                axis.bar([i + offset for i in range(len(labels))],
                         [statistics.mean(row["loss"] for row in rows if row[dimension] == label)
                          for label in labels], width=0.36, label=series)
        axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        axis.set_ylabel("Mean absolute reward per step")
        axis.legend()
        save_plot(f"loss_by_{dimension}", figure)

    top = select_top(studies)
    ranking = _ranking_rows(top)
    save_data("top8_ranking", ranking,
              ["rank", "sampler", "trial_number", "objective", "mean_loss", "cvar_20", "severe_regret_steps", "sampler_seed"])
    if ranking:
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.barh([f"{row['sampler'].upper()} seed {row['sampler_seed']} #{row['trial_number']}" for row in ranking],
                  [row["objective"] for row in ranking])
        axis.invert_yaxis()
        axis.set_xlabel("Objective")
        save_plot("top8_ranking", figure)

    leading = sorted(trials, key=_rank_key)[:20]
    specs = [spec for spec in experiment["search_space"] if spec["low"] < spec["high"]]
    parameter_rows = [
        {"rank": index, "sampler": row["sampler"], "sampler_seed": row["sampler_seed"],
         "trial_number": row["number"],
         "parameter": spec["name"], "value": row["params"][spec["name"]],
         "normalized_value": (row["params"][spec["name"]] - spec["low"]) / (spec["high"] - spec["low"])}
        for index, row in enumerate(leading, 1) for spec in specs
    ]
    save_data("leading_parameters", parameter_rows)
    figure, axis = plt.subplots(figsize=(9, max(5, len(specs) * 0.35)))
    axis.boxplot([[row["normalized_value"] for row in parameter_rows if row["parameter"] == spec["name"]]
                  for spec in specs], orientation="horizontal", tick_labels=[spec["name"] for spec in specs])
    axis.set(xlim=(0, 1), xlabel=f"Normalized bounds across {len(leading)} leading trials")
    save_plot("leading_parameters", figure)

    save_data("parameter_importance", importance, ["sampler", "parameter", "importance"])
    for sampler in groups:
        leading_importance = [row for row in importance if row["sampler"] == sampler][:12]
        if leading_importance:
            figure, axis = plt.subplots(figsize=(8, 5))
            axis.barh([row["parameter"] for row in leading_importance], [row["importance"] for row in leading_importance])
            axis.invert_yaxis()
            axis.set_xlabel(f"{sampler.upper()} fANOVA importance")
            save_plot(f"parameter_importance_{sampler}", figure)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="Read current trial counts and best objective")
    status.add_argument("studies", type=Path, nargs="+")
    source = commands.add_parser("best-source", help="Print the TPE source path with the best completed objective")
    source.add_argument("studies", type=Path, nargs="+")
    for name in ("top8", "plot"):
        command = commands.add_parser(name, help=f"Export {name} from matching studies")
        command.add_argument("studies", type=Path, nargs="+")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            for path in args.studies:
                study = load_snapshot(path)
                counts = dict(Counter(row["state"] for row in study["trials"]))
                best = best_trial(study)
                value = f"#{best['number']} objective={best['objective']:.9g}" if best else "pending"
                print(f"{path}: {counts} best={value}")
        else:
            studies = load_matching_studies(args.studies)
            if args.command == "best-source":
                if any(study["settings"]["sampler"] != "tpe" for study in studies):
                    raise ValueError("CMA-ES warm-start sources must be TPE studies")
                sources = [
                    (best_trial(study)["objective"], path)
                    for path, study in zip(args.studies, studies, strict=True)
                    if best_trial(study) is not None
                ]
                if not sources:
                    raise ValueError("At least one COMPLETE TPE trial is required")
                print(min(sources, key=lambda entry: entry[0])[1].resolve())
            elif args.command == "top8":
                bundle = export_top(studies, args.output)
                print(f"Exported {len(bundle['candidates'])} candidates and the default config to {args.output}")
            else:
                plot_results(studies, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

