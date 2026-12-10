"""Analytical Grey-Box Economic Planner (v3.2) balancing comfort against TOU electricity, carbon, and cold OA costs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any, Protocol, runtime_checkable

import numpy as np

ECONOMIC_MPC_SCHEMA_VERSION = "v3.2"

# Exact schedules matching smart_control/reward/{electricity,natural_gas}_energy_cost.py and energy_scale.py.
WEEKDAY_PRICE_BY_HOUR: tuple[float, ...] = (
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
)
WEEKEND_PRICE_BY_HOUR: tuple[float, ...] = (16.0,) * 24
CARBON_EMISSION_BY_HOUR: tuple[float, ...] = (
    88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
    89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
    102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
    93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
)

C_ELECTRICITY_PER_AHU = 80000.0
C_NATURAL_GAS_PER_AHU = 205000.0
DEFAULT_GAS_PRICE_USD_PER_KWH = 0.0265
DEFAULT_GAS_CARBON_KG_PER_KWH = 53.12 / 293.07107  # ~0.18125 kg CO2 / kWh

MIN_OA_FRACTION = 0.30
MAX_OA_RECIRC_REF_K = 308.15
MIN_COOL_SUP_REF_K = 286.0
STATIC_PRESSURE_MIN_PA = 200.0
STATIC_PRESSURE_MAX_PA = 2000.0


def _elec_marginal_regret(price_cents_kwh: float, carbon_kg_mwh: float) -> float:
    """Return weighted normalized regret per kW/AHU of electricity at given TOU & carbon."""
    ep = price_cents_kwh / 100.0
    ec = carbon_kg_mwh / 1000.0
    max_cost = ep * (C_ELECTRICITY_PER_AHU / 1000.0) + DEFAULT_GAS_PRICE_USD_PER_KWH * (
        C_NATURAL_GAS_PER_AHU / 1000.0
    )
    max_carb = ec * (C_ELECTRICITY_PER_AHU / 1000.0) + DEFAULT_GAS_CARBON_KG_PER_KWH * (
        C_NATURAL_GAS_PER_AHU / 1000.0
    )
    return 0.2 * (ep / max_cost) + 0.2 * (ec / max_carb)


_ELEC_REGRET_MIN = min(
    _elec_marginal_regret(WEEKEND_PRICE_BY_HOUR[h], CARBON_EMISSION_BY_HOUR[h]) for h in range(24)
)
_ELEC_REGRET_MAX = max(
    _elec_marginal_regret(WEEKDAY_PRICE_BY_HOUR[h], CARBON_EMISSION_BY_HOUR[h]) for h in range(24)
)


@dataclass(frozen=True)
class EconomicTargets:
    """Typed boundary contract returned by economic planners (v3.2 LQR & v3.3 MPC)."""

    lo_eff: np.ndarray
    hi_eff: np.ndarray
    ahu_wake_mask: np.ndarray
    tank_bleed_active: bool
    max_heat_pa: np.ndarray


@dataclass(frozen=True)
class EconomicPlannerConfig:
    """Configuration parameters for GreyBoxEconomicPlanner."""

    min_heat_margin_k: float = 0.20
    min_cool_margin_k: float = 0.16
    mid_cool_margin_k: float = 0.22
    morning_guard_margin_k: float = 0.16
    small_zone_margin_retain: float = 0.50
    precool_11h_max_delta_k: float = 0.0
    barrier_band_k: float = 0.25
    oa_heat_pa_base: float = 500.0
    oa_heat_pa_min: float = 280.0
    oa_heat_pa_emergency: float = 500.0
    emergency_heat_err_k: float = 2.2
    eod_relax_window_min: float = 0.0
    eod_heat_relax_window_min: float = 0.0
    bleed_window_min: float = 20.0
    early_bleed_window_min: float = 50.0

    def __post_init__(self) -> None:
        for name, val in asdict(self).items():
            if not math.isfinite(float(val)):
                raise ValueError(f"Non-finite EconomicPlannerConfig.{name}: {val}")
        if self.min_heat_margin_k < 0.0 or self.min_cool_margin_k < 0.0 or self.mid_cool_margin_k < 0.0:
            raise ValueError("Comfort margin floors must be non-negative")
        if self.barrier_band_k <= 0.0:
            raise ValueError("barrier_band_k must be positive")
        if self.oa_heat_pa_min < STATIC_PRESSURE_MIN_PA or self.oa_heat_pa_base < self.oa_heat_pa_min:
            raise ValueError("Invalid oa_heat_pa ordering")
        if self.oa_heat_pa_emergency > STATIC_PRESSURE_MAX_PA or self.oa_heat_pa_emergency < self.oa_heat_pa_base:
            raise ValueError("Invalid oa_heat_pa_emergency bounds")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EconomicPlannerConfig:
        valid = {k: float(v) for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@runtime_checkable
class EconomicPlannerProtocol(Protocol):
    """Typed boundary contract allowing v3.3 MPC solvers to plug cleanly into TransferPolicy."""

    def compute_targets(
        self,
        sched: Any,
        t_all: np.ndarray,
        s_lo: np.ndarray,
        s_hi: np.ndarray,
        ahu_oats: Sequence[float | None] | np.ndarray,
        occ_present: bool | None,
        rls_bank: Any | None,
        **kwargs: Any,
    ) -> EconomicTargets: ...


def marginal_regret_rates(
    local_hour: int | None, is_workday: bool = True
) -> tuple[float, float, float]:
    """Return (lambda_elec_per_kw_ahu, lambda_gas_per_kw_ahu, elec_peak_index_01)."""
    h = 12 if local_hour is None else int(local_hour) % 24
    price_c = WEEKDAY_PRICE_BY_HOUR[h] if is_workday else WEEKEND_PRICE_BY_HOUR[h]
    ep = price_c / 100.0
    ec = CARBON_EMISSION_BY_HOUR[h] / 1000.0
    max_cost = ep * (C_ELECTRICITY_PER_AHU / 1000.0) + DEFAULT_GAS_PRICE_USD_PER_KWH * (
        C_NATURAL_GAS_PER_AHU / 1000.0
    )
    max_carb = ec * (C_ELECTRICITY_PER_AHU / 1000.0) + DEFAULT_GAS_CARBON_KG_PER_KWH * (
        C_NATURAL_GAS_PER_AHU / 1000.0
    )
    lam_elec = 0.2 * (ep / max_cost) + 0.2 * (ec / max_carb)
    lam_gas = 0.2 * (DEFAULT_GAS_PRICE_USD_PER_KWH / max_cost) + 0.2 * (
        DEFAULT_GAS_CARBON_KG_PER_KWH / max_carb
    )
    span = max(1e-12, _ELEC_REGRET_MAX - _ELEC_REGRET_MIN)
    peak_idx = min(1.0, max(0.0, (lam_elec - _ELEC_REGRET_MIN) / span))
    return lam_elec, lam_gas, peak_idx


def oa_heating_overhead(oat_k: np.ndarray, t_ref_k: float = 294.0) -> np.ndarray:
    """Return dimensionless 30% outside-air heating overhead ratio phi_OA >= 0 per AHU."""
    oat_arr = np.asarray(oat_k, dtype=np.float64)
    denom = max(4.0, MAX_OA_RECIRC_REF_K - float(t_ref_k))
    safe_oat = np.where(np.isfinite(oat_arr), oat_arr, float(t_ref_k))
    return MIN_OA_FRACTION * np.maximum(0.0, float(t_ref_k) - safe_oat) / denom


def oa_cooling_lift(oat_k: np.ndarray, t_ref_k: float = 297.0) -> np.ndarray:
    """Return dimensionless 30% hot outside-air chiller lift multiplier kappa_cool >= 1.0 per AHU."""
    oat_arr = np.asarray(oat_k, dtype=np.float64)
    denom = max(4.0, float(t_ref_k) - MIN_COOL_SUP_REF_K)
    safe_oat = np.where(np.isfinite(oat_arr), oat_arr, float(t_ref_k))
    return 1.0 + MIN_OA_FRACTION * np.maximum(0.0, safe_oat - float(t_ref_k)) / denom


class GreyBoxEconomicPlanner:
    """Analytical marginal-cost planner computing per-AHU margins, 30% OA pressure ceilings, and tank bleed."""

    def __init__(self, config: EconomicPlannerConfig | None = None) -> None:
        self.cfg = config or EconomicPlannerConfig()

    def _extract_ahu_retention(self, rls_bank: Any | None, n_ahu: int) -> np.ndarray:
        """Read per-AHU 1-hour thermal retention (1 - exchange)**12 safely without modifying bank state."""
        retention = np.full(n_ahu, 0.85, dtype=np.float64)
        if rls_bank is None:
            return retention
        theta_phys = getattr(rls_bank, "theta_physical", None)
        if theta_phys is None:
            return retention
        theta_arr = np.asarray(theta_phys, dtype=np.float64)
        if theta_arr.shape != (n_ahu, 4):
            return retention
        ready_arr = getattr(rls_bank, "_prediction_ready", None)
        exch = np.clip(theta_arr[:, 1], 0.0, 0.25)
        valid = np.isfinite(exch)
        if ready_arr is not None:
            r_mask = np.asarray(ready_arr, dtype=bool)
            if r_mask.shape == (n_ahu, 2):
                valid = valid & r_mask.any(axis=1)
        computed = np.power(1.0 - exch, 12)
        return np.where(valid, computed, retention)

    def compute_targets(
        self,
        sched: Any,
        t_all: np.ndarray,
        s_lo: np.ndarray,
        s_hi: np.ndarray,
        ahu_oats: Sequence[float | None] | np.ndarray,
        occ_present: bool | None,
        rls_bank: Any | None,
        *,
        zone_ahu_idx: np.ndarray | None = None,
        nonempty_ahu: Sequence[int] | np.ndarray | None = None,
        n_ahu: int | None = None,
        base_lo_eff: np.ndarray | None = None,
        base_hi_eff: np.ndarray | None = None,
        z_boost: np.ndarray | None = None,
        ahu_max_heat_err: np.ndarray | None = None,
        ahu_heat_zone_frac: np.ndarray | None = None,
        remaining_min: float = -1.0,
        comfort_now: bool = True,
        seen_occupant_today: bool = False,
        max_heat_global: float = 0.0,
        ahu_wake_mask: np.ndarray | None = None,
        oat_ema: float | None = None,
        morning_start_hour: int = 6,
    ) -> EconomicTargets:
        """Compute analytically balanced comfort margins, 30% OA heating pressure caps, and bleed flag."""
        n_zones = int(len(s_lo))
        k_ahu = int(len(ahu_oats) if n_ahu is None else n_ahu)
        if k_ahu < 1:
            wake = np.zeros(0, dtype=bool)
            return EconomicTargets(
                lo_eff=np.array(s_lo, dtype=np.float64, copy=True),
                hi_eff=np.array(s_hi, dtype=np.float64, copy=True),
                ahu_wake_mask=wake,
                tank_bleed_active=False,
                max_heat_pa=np.empty(0, dtype=np.float64),
            )

        if nonempty_ahu is None:
            ne_ahu = np.arange(k_ahu, dtype=np.intp)
        else:
            ne_ahu = np.asarray(nonempty_ahu, dtype=np.intp)
        if zone_ahu_idx is None:
            z_ahu = np.zeros(n_zones, dtype=np.intp)
        else:
            z_ahu = np.asarray(zone_ahu_idx, dtype=np.intp)

        oat_vec = np.array(
            [float(v) if (v is not None and math.isfinite(float(v))) else np.nan for v in ahu_oats],
            dtype=np.float64,
        )
        if oat_vec.shape != (k_ahu,):
            oat_vec = np.resize(oat_vec, k_ahu)

        cur_hour = getattr(sched, "local_hour", None) if sched is not None else None
        local_dow = getattr(sched, "local_dow", None) if sched is not None else None
        is_workday = True if local_dow is None else (int(local_dow) < 5)

        _, lam_gas, peak_idx = marginal_regret_rates(cur_hour, is_workday=is_workday)
        _, lam_gas_ref, _ = marginal_regret_rates(3, is_workday=True)
        gas_scale = min(1.05, max(0.85, lam_gas / max(1e-12, lam_gas_ref)))

        t_lo_ref = float(np.nanmedian(s_lo)) if n_zones > 0 else 294.0
        t_hi_ref = float(np.nanmedian(s_hi)) if n_zones > 0 else 297.0
        phi_oa = oa_heating_overhead(oat_vec, t_ref_k=t_lo_ref)
        kappa_cool = oa_cooling_lift(oat_vec, t_ref_k=t_hi_ref)
        retention = self._extract_ahu_retention(rls_bank, k_ahu)

        base_lo_arr = np.asarray(s_lo if base_lo_eff is None else base_lo_eff, dtype=np.float64)
        base_hi_arr = np.asarray(s_hi if base_hi_eff is None else base_hi_eff, dtype=np.float64)
        base_mh = np.maximum(0.0, base_lo_arr - s_lo)
        base_mc = np.maximum(0.0, s_hi - base_hi_arr)
        boost_z = np.zeros(n_zones, dtype=np.float64) if z_boost is None else np.asarray(z_boost, dtype=np.float64)

        cfg = self.cfg
        guard_hour = (cur_hour is None) or (cur_hour == int(morning_start_hour)) or (occ_present is False)
        t_arr = np.asarray(t_all, dtype=np.float64)
        if t_arr.shape == (n_zones,):
            t_fin = np.isfinite(t_arr)
            h_headroom_z = np.where(t_fin, np.clip((t_arr - s_lo) / cfg.barrier_band_k, 0.0, 1.0), 0.0)
            c_headroom_z = np.where(t_fin, np.clip((s_hi - t_arr) / cfg.barrier_band_k, 0.0, 1.0), 0.0)
        else:
            h_headroom_z = np.zeros(n_zones, dtype=np.float64)
            c_headroom_z = np.zeros(n_zones, dtype=np.float64)

        # 1. Barrier-weighted marginal cost balancing for heating setpoint lo_eff
        alpha_heat_ahu = np.clip((phi_oa - 0.75) / 0.45, 0.0, 1.0) * gas_scale
        alpha_heat_ahu = np.clip(alpha_heat_ahu, 0.0, 1.0)
        if n_zones > 0 and len(ne_ahu) > 0:
            alpha_heat_z = alpha_heat_ahu[ne_ahu][z_ahu]
            kappa_cool_z = kappa_cool[ne_ahu][z_ahu]
            oat_finite_z = np.isfinite(oat_vec[ne_ahu])[z_ahu]
            oat_val_z = oat_vec[ne_ahu][z_ahu]
            r_1h_z = retention[ne_ahu][z_ahu]
        else:
            alpha_heat_z = np.zeros(n_zones, dtype=np.float64)
            kappa_cool_z = np.ones(n_zones, dtype=np.float64)
            oat_finite_z = np.zeros(n_zones, dtype=bool)
            oat_val_z = np.full(n_zones, np.nan, dtype=np.float64)
            r_1h_z = np.full(n_zones, 0.85, dtype=np.float64)

        target_mh = cfg.min_heat_margin_k + cfg.small_zone_margin_retain * boost_z
        mh_z = base_mh - (alpha_heat_z * h_headroom_z) * np.maximum(0.0, base_mh - target_mh)
        if guard_hour:
            mh_z = np.maximum(mh_z, np.minimum(base_mh, cfg.morning_guard_margin_k + boost_z))
        elif (
            comfort_now
            and seen_occupant_today
            and cfg.eod_heat_relax_window_min > 0.0
            and 0.0 <= float(remaining_min) <= cfg.eod_heat_relax_window_min
        ):
            coast_h_frac = min(
                1.0, max(0.0, 1.0 - float(remaining_min) / max(1.0, cfg.eod_heat_relax_window_min))
            )
            mh_z = mh_z * (1.0 - 0.50 * coast_h_frac * h_headroom_z)

        # 2. Barrier-weighted marginal cost balancing for cooling setpoint hi_eff
        hot_load_01 = np.clip((kappa_cool_z - 1.0) / 0.45, 0.0, 1.0)
        if guard_hour:
            mc_z = np.maximum(
                np.minimum(base_mc, cfg.morning_guard_margin_k + boost_z),
                base_mc - 0.25 * (hot_load_01 * c_headroom_z) * np.maximum(0.0, base_mc - cfg.morning_guard_margin_k),
            )
        elif cur_hour >= 12:
            # Peak electricity (20c weekday, 93-105 kg/MWh carbon) + peak afternoon chiller lift:
            # relax hi_eff only where zone temperature still has barrier headroom inside s_hi.
            alpha_cool_z = np.clip(0.55 * peak_idx + 0.45 * hot_load_01, 0.0, 1.0)
            target_mc = cfg.min_cool_margin_k + cfg.small_zone_margin_retain * boost_z
            mc_z = base_mc - (alpha_cool_z * c_headroom_z) * np.maximum(0.0, base_mc - target_mc)
        elif (
            cur_hour == 11
            and cfg.precool_11h_max_delta_k > 0.0
            and is_workday
            and comfort_now
            and oat_ema is not None
            and math.isfinite(oat_ema)
            and oat_ema > 296.0
        ):
            # Optional 11:00-11:55 pre-cool nudge before the 12:00 18c->20c step on high-retention AHUs.
            precool_eligible = oat_finite_z & (oat_val_z > s_hi) & (r_1h_z >= 0.80)
            precool_shift = np.where(
                precool_eligible,
                cfg.precool_11h_max_delta_k * np.clip((r_1h_z - 0.75) / 0.20, 0.0, 1.0),
                0.0,
            )
            target_mid_mc = cfg.mid_cool_margin_k + cfg.small_zone_margin_retain * boost_z
            mc_z = np.where(
                precool_eligible,
                base_mc + precool_shift,
                base_mc - (hot_load_01 * c_headroom_z) * np.maximum(0.0, base_mc - target_mid_mc),
            )
        else:
            # Morning steady hours (07-11h or weekends): barrier-gated moderate margin trim in hot climates.
            target_mid_mc = cfg.mid_cool_margin_k + cfg.small_zone_margin_retain * boost_z
            mc_z = base_mc - (hot_load_01 * c_headroom_z) * np.maximum(0.0, base_mc - target_mid_mc)

        # Optional occupied EOD cooling relax (disabled by default at 0.0 to avoid evening drift).
        if (
            cfg.eod_relax_window_min > 0.0
            and comfort_now
            and seen_occupant_today
            and 0.0 <= float(remaining_min) <= cfg.eod_relax_window_min
        ):
            coast_frac = min(1.0, max(0.0, 1.0 - float(remaining_min) / max(1.0, cfg.eod_relax_window_min)))
            mc_z = mc_z * (1.0 - 0.75 * coast_frac * c_headroom_z)

        lo_eff = s_lo + np.maximum(0.0, mh_z)
        hi_eff = s_hi - np.maximum(0.0, mc_z)

        # Prevent band crossing
        narrow = lo_eff >= (hi_eff - 0.10)
        if np.any(narrow):
            mid = 0.5 * (s_lo + s_hi)
            lo_eff = np.where(narrow, mid - 0.05, lo_eff)
            hi_eff = np.where(narrow, mid + 0.05, hi_eff)

        # 3. 30% OA marginal heating static pressure ceiling max_heat_pa[K]
        max_h_err = (
            np.zeros(k_ahu, dtype=np.float64)
            if ahu_max_heat_err is None
            else np.asarray(ahu_max_heat_err, dtype=np.float64)
        )
        heat_frac = (
            np.zeros(k_ahu, dtype=np.float64)
            if ahu_heat_zone_frac is None
            else np.asarray(ahu_heat_zone_frac, dtype=np.float64)
        )
        oa_severity = np.clip((phi_oa - 0.65) / 0.50, 0.0, 1.0)
        # In severe cold with few zones heating, tighten fan pressure to avoid dumping 30% freezing OA
        # into idle zones; as more zones require heat, relax halfway back to base.
        pa_tight = cfg.oa_heat_pa_base - (cfg.oa_heat_pa_base - cfg.oa_heat_pa_min) * oa_severity * (
            1.0 - 0.55 * np.clip(heat_frac, 0.0, 1.0)
        )
        # Emergency unlock when a zone trails > emergency_heat_err_k (prevents quadratic d > 5 K cliff)
        emerg_frac = np.clip((max_h_err - cfg.emergency_heat_err_k) / 2.0, 0.0, 1.0)
        max_heat_pa = np.where(
            emerg_frac > 0.0,
            cfg.oa_heat_pa_base + emerg_frac * (cfg.oa_heat_pa_emergency - cfg.oa_heat_pa_base),
            pa_tight,
        )
        max_heat_pa = np.clip(max_heat_pa, STATIC_PRESSURE_MIN_PA, STATIC_PRESSURE_MAX_PA)

        # 4. End-of-day boiler tank bleed activation
        in_standard_bleed = 0.0 <= float(remaining_min) <= cfg.bleed_window_min
        in_early_mild_bleed = (
            0.0 <= float(remaining_min) <= cfg.early_bleed_window_min
            and float(max_heat_global) <= 0.25
        )
        tank_bleed_active = bool(
            comfort_now
            and seen_occupant_today
            and (in_standard_bleed or in_early_mild_bleed)
        )

        wake = (
            np.ones(k_ahu, dtype=bool)
            if ahu_wake_mask is None
            else np.asarray(ahu_wake_mask, dtype=bool).copy()
        )
        return EconomicTargets(
            lo_eff=lo_eff,
            hi_eff=hi_eff,
            ahu_wake_mask=wake,
            tank_bleed_active=tank_bleed_active,
            max_heat_pa=max_heat_pa,
        )
