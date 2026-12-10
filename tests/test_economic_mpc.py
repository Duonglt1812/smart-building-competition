"""Unit tests for v3.2 GreyBoxEconomicPlanner and analytical marginal-cost helpers."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.baselines.economic_mpc import (
    ECONOMIC_MPC_SCHEMA_VERSION,
    EconomicPlannerConfig,
    EconomicPlannerProtocol,
    EconomicTargets,
    GreyBoxEconomicPlanner,
    marginal_regret_rates,
    oa_cooling_lift,
    oa_heating_overhead,
)
from smart_buildings.baselines.g36_components import ScheduleTelemetry


@dataclass(frozen=True)
class _MockBank:
    theta_physical: np.ndarray
    _prediction_ready: np.ndarray


def test_economic_planner_config_and_protocol() -> None:
    assert ECONOMIC_MPC_SCHEMA_VERSION == "v3.2"
    cfg = EconomicPlannerConfig()
    restored = EconomicPlannerConfig.from_dict({**cfg.to_dict(), "ignored": 1.0})
    assert restored == cfg
    planner = GreyBoxEconomicPlanner(cfg)
    assert isinstance(planner, EconomicPlannerProtocol)


def test_marginal_regret_rates_weekday_vs_weekend() -> None:
    lam_e_03, _, idx_03 = marginal_regret_rates(3, is_workday=True)
    lam_e_08, _, idx_08 = marginal_regret_rates(8, is_workday=True)
    lam_e_15, _, idx_15 = marginal_regret_rates(15, is_workday=True)
    lam_e_20, _, idx_20 = marginal_regret_rates(20, is_workday=True)
    lam_e_wknd, _, idx_wknd = marginal_regret_rates(15, is_workday=False)

    assert lam_e_03 < lam_e_08 < lam_e_15
    assert lam_e_20 < lam_e_15
    assert lam_e_wknd < lam_e_15
    assert 0.0 <= idx_03 <= 0.05
    assert 0.85 <= idx_15 <= 1.0
    assert 0.30 < idx_wknd < 0.45


def test_oa_overhead_and_cooling_lift_physics() -> None:
    oats = np.array([240.15, 273.15, 288.15, 294.0, 297.0, 315.15, np.nan])
    phi = oa_heating_overhead(oats, t_ref_k=294.0)
    assert math.isclose(phi[0], 0.30 * (294.0 - 240.15) / (308.15 - 294.0), rel_tol=1e-6)
    assert phi[0] > phi[1] > phi[2] > phi[3] == 0.0
    assert phi[6] == 0.0  # NaN safe

    kappa = oa_cooling_lift(oats, t_ref_k=297.0)
    assert kappa[4] == 1.0
    assert kappa[5] > 1.45
    assert kappa[6] == 1.0  # NaN safe


def test_peak_cooling_relaxation_and_11h_retention_precool() -> None:
    planner_11h = GreyBoxEconomicPlanner(EconomicPlannerConfig(precool_11h_max_delta_k=0.20))
    planner = GreyBoxEconomicPlanner()
    n_z = 4
    s_lo = np.full(n_z, 294.0)
    s_hi = np.full(n_z, 297.0)
    base_lo = s_lo + 0.30
    base_hi = s_hi - 0.35
    z_boost = np.zeros(n_z)
    # Zone 0,1,2 comfortable (c_headroom=1); Zone 3 already at s_hi (c_headroom=0 keeps full base_hi)
    t_all = np.array([296.5, 296.5, 296.5, 297.0])
    z_ahu = np.array([0, 0, 1, 1], dtype=np.intp)
    ne_ahu = np.array([0, 1], dtype=np.intp)
    ahu_oats = [312.0, 312.0]

    # AHU 0 has high 1h retention (~0.94), AHU 1 has leaky envelope (~0.35)
    bank = _MockBank(
        theta_physical=np.array([[0.0, 0.005, 0.08, -0.08], [0.0, 0.08, 0.08, -0.08]]),
        _prediction_ready=np.ones((2, 2), dtype=bool),
    )

    # Optional 11h weekday hook: only high-retention AHU 0 pre-cools when configured
    sched_11 = ScheduleTelemetry(True, True, True, 0.0, None, 11, 2)
    t11 = planner_11h.compute_targets(
        sched_11, t_all, s_lo, s_hi, ahu_oats, True, bank,
        zone_ahu_idx=z_ahu, nonempty_ahu=ne_ahu, n_ahu=2,
        base_lo_eff=base_lo, base_hi_eff=base_hi, z_boost=z_boost,
        ahu_max_heat_err=np.zeros(2), ahu_heat_zone_frac=np.zeros(2),
        remaining_min=480.0, comfort_now=True, seen_occupant_today=True,
        max_heat_global=0.0, oat_ema=305.0,
    )
    assert t11.hi_eff[0] < base_hi[0]
    assert t11.hi_eff[2] > base_hi[2]

    # Hour 15 peak: Barrier-LQR relaxes healthy zones (c_headroom=1) toward s_hi, while zone at s_hi keeps base_hi
    sched_15 = ScheduleTelemetry(True, True, True, 0.0, None, 15, 2)
    t15 = planner.compute_targets(
        sched_15, t_all, s_lo, s_hi, ahu_oats, True, bank,
        zone_ahu_idx=z_ahu, nonempty_ahu=ne_ahu, n_ahu=2,
        base_lo_eff=base_lo, base_hi_eff=base_hi, z_boost=z_boost,
        ahu_max_heat_err=np.zeros(2), ahu_heat_zone_frac=np.zeros(2),
        remaining_min=240.0, comfort_now=True, seen_occupant_today=True,
        max_heat_global=0.0, oat_ema=305.0,
    )
    assert base_hi[0] < t15.hi_eff[0] < s_hi[0]
    assert math.isclose(float(t15.hi_eff[3]), float(base_hi[3]), abs_tol=1e-9)
    assert np.all(t15.lo_eff <= t15.hi_eff - 0.10)


def test_arctic_oa_pressure_cap_and_emergency_unlock() -> None:
    planner = GreyBoxEconomicPlanner()
    n_z = 4
    s_lo = np.full(n_z, 294.0)
    s_hi = np.full(n_z, 297.0)
    z_ahu = np.array([0, 0, 1, 1], dtype=np.intp)
    ne_ahu = np.array([0, 1], dtype=np.intp)
    sched_10 = ScheduleTelemetry(True, True, True, 0.0, None, 10, 1)

    # -33 C (240.15 K): AHU 0 has 1 struggling zone (293.5 <= s_lo) + 1 healthy zone (294.5 >= s_lo+0.25)
    tgt = planner.compute_targets(
        sched_10, np.array([293.5, 294.5, 289.8, 291.0]),
        s_lo, s_hi, [240.15, 240.15], True, None,
        zone_ahu_idx=z_ahu, nonempty_ahu=ne_ahu, n_ahu=2,
        base_lo_eff=s_lo + 0.30, base_hi_eff=s_hi - 0.35, z_boost=np.zeros(n_z),
        ahu_max_heat_err=np.array([0.5, 4.2]),
        ahu_heat_zone_frac=np.array([0.5, 1.0]),
        remaining_min=540.0, comfort_now=True, seen_occupant_today=True,
        max_heat_global=4.2,
    )
    assert isinstance(tgt, EconomicTargets)
    assert math.isclose(float(tgt.lo_eff[0]), s_lo[0] + 0.30, abs_tol=1e-9)  # Struggling zone keeps full margin
    assert tgt.lo_eff[1] < s_lo[1] + 0.23  # Healthy zone tightens economic margin at -33 C
    assert 280.0 <= tgt.max_heat_pa[0] <= 420.0  # Reduced fan pressure cuts 30% freezing OA waste
    assert math.isclose(float(tgt.max_heat_pa[1]), 500.0, abs_tol=1e-6)  # Restores full 500 Pa cap under severe deficit
    assert not tgt.tank_bleed_active


def test_morning_guard_early_bleed_and_nan_oat_safety() -> None:
    planner = GreyBoxEconomicPlanner()
    s_lo = np.array([294.0, 294.0])
    s_hi = np.array([297.0, 297.0])
    # At 06:00 or occ_present=False, guard margins >= 0.16 K must hold; NaN OAT must remain finite
    sched_06 = ScheduleTelemetry(True, True, True, 0.0, None, 6, 0)
    t06 = planner.compute_targets(
        sched_06, np.array([294.12, 296.88]), s_lo, s_hi, [np.nan, None], False, None,
        zone_ahu_idx=np.array([0, 1], dtype=np.intp), nonempty_ahu=[0, 1], n_ahu=2,
        base_lo_eff=s_lo + 0.30, base_hi_eff=s_hi - 0.35, z_boost=np.zeros(2),
        ahu_max_heat_err=np.zeros(2), ahu_heat_zone_frac=np.zeros(2),
        remaining_min=780.0, comfort_now=True, seen_occupant_today=False,
        max_heat_global=0.0,
    )
    assert np.all(np.isfinite(t06.lo_eff)) and np.all(np.isfinite(t06.hi_eff))
    assert np.all(np.isfinite(t06.max_heat_pa))
    assert float(t06.lo_eff[0]) >= 294.16
    assert float(t06.hi_eff[1]) <= 296.84

    # Early mild bleed at remaining=45 min with low max_heat_global=0.1 <= 0.25 -> True
    # Standard compatibility at remaining=30 min with max_heat_global=0.6 > 0.25 -> False
    sched_18 = ScheduleTelemetry(True, True, True, 0.0, None, 18, 0)
    t_mild = planner.compute_targets(
        sched_18, np.array([293.9, 296.0]), s_lo, s_hi, [275.0, 275.0], True, None,
        zone_ahu_idx=np.array([0, 1], dtype=np.intp), nonempty_ahu=[0, 1], n_ahu=2,
        base_lo_eff=s_lo + 0.30, base_hi_eff=s_hi - 0.35, z_boost=np.zeros(2),
        ahu_max_heat_err=np.zeros(2), ahu_heat_zone_frac=np.zeros(2),
        remaining_min=45.0, comfort_now=True, seen_occupant_today=True,
        max_heat_global=0.10,
    )
    assert t_mild.tank_bleed_active
    t_cold = planner.compute_targets(
        sched_18, np.array([293.4, 296.0]), s_lo, s_hi, [275.0, 275.0], True, None,
        zone_ahu_idx=np.array([0, 1], dtype=np.intp), nonempty_ahu=[0, 1], n_ahu=2,
        base_lo_eff=s_lo + 0.30, base_hi_eff=s_hi - 0.35, z_boost=np.zeros(2),
        ahu_max_heat_err=np.array([0.6, 0.0]), ahu_heat_zone_frac=np.array([0.5, 0.0]),
        remaining_min=30.0, comfort_now=True, seen_occupant_today=True,
        max_heat_global=0.60,
    )
    assert not t_cold.tank_bleed_active
