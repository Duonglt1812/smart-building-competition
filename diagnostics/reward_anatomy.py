#!/usr/bin/env python3
"""Xray tool to analyze the reward components and identify the scenarios with the highest loss.

to run:
    .venv/bin/python3 diagnostics/reward_anatomy.py results/smoke_test --policy transfer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def discover_scenarios(results_dir: Path, policy: str) -> list[tuple[str, Path]]:
    """Scan all scenarios in results_dir/policy/ for summary.json.

    Returns:
        list of (scenario_key, policy_dir), e.g.:
        [("building_train_1/atlanta_2", Path("results/.../transfer")), ...]
    """
    scenarios: list[tuple[str, Path]] = []
    for summary_path in sorted(results_dir.glob(f"building_*/*/{policy}/summary.json")):
        policy_dir = summary_path.parent
        scenario_key = f"{policy_dir.parent.parent.name}/{policy_dir.parent.name}"
        scenarios.append((scenario_key, policy_dir))
    return scenarios


def classify_time_regimes(df: pd.DataFrame) -> pd.Series:
    """Classify each timestep into one of 4 states:
    'Occupied', 'Lunch', 'Holiday', or 'Unoccupied'.

    Requires: `df` must have 'timestamp' and 'total_occupancy' columns.
    """
    ts = pd.to_datetime(df["timestamp"])
    occ = df["total_occupancy"]

    # Unoccupied
    regimes = pd.Series("Unoccupied", index=df.index, dtype="object")

    # Daily 
    daily_occ = occ.groupby(ts.dt.date).transform("sum")
    is_weekday = ts.dt.dayofweek < 5
    regimes[is_weekday & (daily_occ == 0)] = "Holiday"

    # Lunch
    is_lunch = ts.dt.hour == 12
    regimes[is_weekday & (daily_occ > 0) & is_lunch & (occ == 0)] = "Lunch"
    
    # Occupied
    regimes[occ > 0] = "Occupied"

    return regimes


def analyze_scenario(scenario_key: str, policy_dir: Path) -> dict:
    """Read summary.json & reward_components.csv of a scenario to extract X-ray data."""
    with open(policy_dir / "summary.json") as f:
        summary = json.load(f)

    rc_path = policy_dir / "reward_components.csv"
    rc_df = pd.read_csv(rc_path)

    total_steps = int(summary.get("total_steps", len(rc_df)))
    total_reward = float(summary.get("total_reward", 0.0))
    mae = abs(total_reward / total_steps) if total_steps > 0 else 0.0

    # Regime classification (Occupied / Unoccupied / Lunch / Holiday)
    regimes = classify_time_regimes(rc_df)
    rc_df["regime"] = regimes
    rc_df["hour"] = pd.to_datetime(rc_df["timestamp"]).dt.hour

    # Positive loss
    rc_df["loss"] = -rc_df["agent_reward"]

    # Regime loss (Occupied / Unoccupied / Lunch / Holiday)
    regime_loss: dict[str, float] = {}
    regime_loss = rc_df.groupby("regime")["loss"].sum().to_dict()

    # Use the reward's normalized components and express each penalty as positive loss.
    w_p = summary.get("productivity_weight", 0.6)
    w_e = summary.get("energy_weight", 0.2)
    w_c = summary.get("carbon_weight", 0.2)
    energy_loss_by_step = w_e * rc_df["normalized_energy_cost"]
    electricity_cost = rc_df["electricity_energy_cost"]
    combined_cost = electricity_cost + rc_df["natural_gas_energy_cost"]
    electricity_share = electricity_cost.div(combined_cost.where(combined_cost != 0.0)).fillna(0.0)
    electricity_loss = float((energy_loss_by_step * electricity_share).sum())
    energy_loss = float(energy_loss_by_step.sum())
    component_loss = {
        "comfort": float(-w_p * rc_df["normalized_productivity_regret"].sum()),
        "energy": energy_loss,
        "electricity": electricity_loss,
        "gas": energy_loss - electricity_loss,
        "carbon": float(w_c * rc_df["normalized_carbon_emission"].sum()),
    }

    # Hourly loss 
    hourly_loss: dict[int, float] = {}
    hourly_loss = rc_df.groupby("hour")["loss"].sum().to_dict()

    return {
        "scenario": scenario_key,
        "steps": total_steps,
        "mae": mae,
        "total_loss": -total_reward,
        "ms_per_step": float(summary.get("seconds_per_step", 0.0)) * 1000.0,
        "regime_loss": regime_loss,
        "component_loss": component_loss,
        "hourly_loss": hourly_loss,
    }


def print_xray_report(records: list[dict], policy: str) -> None:
    """Print the X-ray report for a policy."""
    n = len(records)
    mean_mae = float(np.mean([r["mae"] for r in records]))
    latencies_ms = [r["ms_per_step"] for r in records]
    p50_ms = float(np.percentile(latencies_ms, 50))
    p99_ms = float(np.percentile(latencies_ms, 99))

    # Evaluate time to run 30 scenarios x 8640 steps
    est_30_hours = (np.mean(latencies_ms) / 1000.0) * 8640 * 30 / 3600.0

    print("=" * 72)
    print(f"X-RAY REPORT | policy={policy} | scenarios={n} | Mean MAE={mean_mae:.5f}")
    print("=" * 72)

    # Print the loss breakdown by components
    print("\n[1] Print the loss breakdown by components:")
    components = ("comfort", "energy", "electricity", "gas", "carbon")
    totals = {
        component: sum(record["component_loss"][component] for record in records)
        for component in components
    }
    total_loss = totals["comfort"] + totals["energy"] + totals["carbon"]
    rows = (
        ("Comfort", "comfort"),
        ("Energy", "energy"),
        ("Electricity", "electricity"),
        ("Gas", "gas"),
        ("Carbon", "carbon"),
    )
    for label, component in rows:
        loss = totals[component]
        share = loss / total_loss if total_loss > 0.0 else 0.0
        print(f"  {label:<12} {loss:>12.4f} | {share:>7.2%}")

    # Print the loss breakdown by occupancy regime (Occupied / Unoccupied / Lunch / Holiday).
    print("\n[2] Print the loss breakdown by occupancy regime (Occupied / Unoccupied / Lunch / Holiday):")
    regime_loss = {
        regime: sum(record["regime_loss"].get(regime, 0.0) for record in records)
        for regime in ("Occupied", "Lunch", "Holiday", "Unoccupied")
    }
    total_regime_loss = sum(regime_loss.values())
    for regime, loss in regime_loss.items():
        share = loss / total_regime_loss if total_regime_loss > 0.0 else 0.0
        print(f"  {regime:<12} {loss:>12.4f} | {share:>7.2%}")

    # Print the 5 scenarios with the highest loss.
    print("\n[3] Print the 5 scenarios with the highest loss:")
    top_scenarios = sorted(records, key=lambda r: r["mae"], reverse=True)[:5]
    for rank, rec in enumerate(top_scenarios, 1):
        print(f"  #{rank} {rec['scenario']:30s} | MAE={rec['mae']:.5f} | {rec['ms_per_step']:.1f} ms/step")

    # Print the five hours of the day with the highest loss.
    print("\n[4] Top 5 hours of the day with the highest loss")
    houly_loss = {key: sum(r['hourly_loss'][key] for r in records) for key in records[0]['hourly_loss']}
    total_hourly_loss = sum(houly_loss.values())
    top_hourly_loss = sorted(houly_loss.items(), key=lambda x: x[1], reverse=True)[:5]
    for hour, loss in top_hourly_loss:
        share = loss / total_hourly_loss if total_hourly_loss > 0.0 else 0.0
        print(f"  {hour}:00-{hour+1}:00 | {loss:>12.4f} | {share:>7.2%}")
    

    # Check runtime against Kaggle’s nine-hour CPU limit.
    print("\n[5] Runtime check (Kaggle limit: 9 hours)")
    print(f"  p50 = {p50_ms:.2f} ms/step | p99 = {p99_ms:.2f} ms/step")
    print(f"  Estimated total runtime for 30x8640 steps: ~{est_30_hours:.2f} hours")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="Results dir")
    parser.add_argument("--policy", default="transfer", help="Policy name")
    args = parser.parse_args()

    scenarios = discover_scenarios(args.results_dir, args.policy)
    if not scenarios:
        print(f"No summary.json found for policy='{args.policy}' in {args.results_dir}")
        return 1

    records = [analyze_scenario(key, p_dir) for key, p_dir in scenarios]
    print_xray_report(records, args.policy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
