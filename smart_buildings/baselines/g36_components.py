"""Supervisory control building blocks and shared configuration for v2+ HVAC policies."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Literal, Protocol, runtime_checkable

import numpy as np

STEP_MINUTES = 5
DEFAULT_OCC_NORM_CONSTANT = 125.0
DEFAULT_EMPTY_NORM_FLOOR = -DEFAULT_OCC_NORM_CONSTANT / (DEFAULT_OCC_NORM_CONSTANT + 1.0)
POLICY_CONFIG_SCHEMA_VERSION = "v2.1"
FROZEN_OPTUNA_GROUP_COUNT = 16


@dataclass(frozen=True)
class ParamSpec:
    """Authoritative Optuna hyperparameter bound specification within the frozen 16-group schema."""

    name: str
    group: int
    block: str
    low: float
    high: float
    default: float
    kind: str = "float"


FROZEN_OPTUNA_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("eco_frost_temp_k", 1, "Block 1", 274.0, 282.0, 275.5, "float"),
    ParamSpec("cold_setback_max_drop_k", 2, "Block 1", 3.0, 20.0, 18.5, "float"),
    ParamSpec("holiday_grace_min", 3, "Block 1", 20, 80, 35, "int"),
    ParamSpec("lunch_relax_k", 4, "Block 1", 0.0, 1.2, 0.50, "float"),
    ParamSpec("coast_window_min", 5, "Block 1", 5, 45, 10, "int"),
    ParamSpec("margin_heat_k", 6, "Block 1-2", 0.05, 0.55, 0.30, "float"),
    ParamSpec("margin_cool_k", 7, "Block 1-2", 0.05, 0.55, 0.35, "float"),
    ParamSpec("small_zone_boost", 8, "Block 2", 0.0, 0.40, 0.10, "float"),
    ParamSpec("damper_full_k", 9, "Block 2", 0.6, 2.5, 1.20, "float"),
    ParamSpec("reheat_full_k", 9, "Block 2", 0.6, 2.5, 1.20, "float"),
    ParamSpec("kp_ahu", 10, "Block 2", 0.20, 1.00, 0.60, "float"),
    ParamSpec("ki_ahu", 10, "Block 2", 0.005, 0.60, 0.35, "float"),
    ParamSpec("damper_starve_thresh", 11, "Block 2", 0.75, 0.95, 0.85, "float"),
    ParamSpec("p_step_up", 12, "Block 2", 0.05, 0.20, 0.08, "float"),
    ParamSpec("p_step_down", 12, "Block 2", 0.02, 0.10, 0.04, "float"),
    ParamSpec("reheat_expand_thresh", 13, "Block 2", 0.35, 0.95, 0.65, "float"),
    ParamSpec("hws_min_frac", 14, "Block 2", 0.45, 0.95, 0.75, "float"),
    ParamSpec("precool_tou_delta_k", 15, "Block 2", 0.0, 1.2, 0.50, "float"),
    ParamSpec("rls_forget_lambda", 16, "Block 3", 0.985, 0.998, 0.995, "float"),
    ParamSpec("ramp_safety_factor", 16, "Block 3", 0.90, 1.40, 1.05, "float"),
)


class SupervisoryMode(str, Enum):
    """Daily operating regime determined by occupancy and schedule telemetry."""

    UNOCCUPIED_OFF = "unoccupied_off"
    HOLIDAY_RELEASE = "holiday_release"
    LUNCH_VACANCY = "lunch_vacancy"
    PRE_CONDITIONING = "pre_conditioning"
    OCCUPIED = "occupied"
    PRE_DEPARTURE_COAST = "pre_departure_coast"


@dataclass(frozen=True)
class PolicyConfig:
    """Typed 24-parameter configuration shared across physics, RLS, and Optuna."""

    # Block 1: Supervisory
    eco_frost_temp_k: float = 275.5
    cold_setback_max_drop_k: float = 18.5
    holiday_grace_min: int = 35
    lunch_relax_k: float = 0.50
    lunch_guard_min: int = 45
    margin_heat_k: float = 0.30
    margin_cool_k: float = 0.35
    coast_window_min: int = 5
    # Block 2: ASHRAE G36
    small_zone_boost: float = 0.10
    damper_full_k: float = 1.20
    reheat_full_k: float = 1.20
    max_heat_damper: float = 1.00
    cool_gain: float = 3.00
    kp_ahu: float = 0.78
    ki_ahu: float = 0.58
    damper_starve_thresh: float = 0.90
    p_step_up: float = 0.08
    p_step_down: float = 0.025
    reheat_expand_thresh: float = 0.65
    hws_min_frac: float = 0.75
    hws_hyst_k: float = 0.40
    precool_tou_delta_k: float = 0.80
    # Block 3: Online RLS (integrated in Step 1.5 / 2.3)
    rls_forget_lambda: float = 0.995
    ramp_safety_factor: float = 1.05

    @classmethod
    def v21_defaults(cls) -> PolicyConfig:
        """Return the original v2.1–v2.3 baseline defaults for bit-for-bit parity tests."""
        return cls(
            coast_window_min=10,
            kp_ahu=0.60,
            ki_ahu=0.35,
            damper_starve_thresh=0.85,
            p_step_down=0.04,
            precool_tou_delta_k=0.50,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PolicyConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def optuna_specs(cls) -> tuple[ParamSpec, ...]:
        """Return the frozen 16-group Optuna hyperparameter specification."""
        return FROZEN_OPTUNA_SPECS

    def validate_optuna_bounds(self) -> None:
        """Validate that all frozen Optuna fields exist, are finite, and sit within [low, high]."""
        for spec in FROZEN_OPTUNA_SPECS:
            if spec.name not in self.__dataclass_fields__:
                raise ValueError(f"Missing PolicyConfig field for Optuna spec: {spec.name}")
            val = float(getattr(self, spec.name))
            if not np.isfinite(val):
                raise ValueError(f"Non-finite PolicyConfig.{spec.name}: {val}")
            if val < spec.low or val > spec.high:
                raise ValueError(
                    f"PolicyConfig.{spec.name}={val} out of Optuna bounds [{spec.low}, {spec.high}]"
                )


@dataclass(frozen=True)
class ThermalLeadTime:
    """Two-way lead-time prediction returned by an online thermal estimator."""

    lead_time_min: float
    direction: Literal["heat", "cool", "none"]
    is_ready: bool
    est_tau_min: float | None = None


@runtime_checkable
class ThermalLeadTimeEstimator(Protocol):
    """Typed boundary contract between TV1 TransferPolicy and TV2 OnlineThermalRLS."""

    def update(
        self,
        t_min_k: float,
        t_max_k: float,
        t_mean_k: float,
        oat_k: float,
        u_heat: float,
        u_cool: float,
        dt_min: float = 5.0,
    ) -> None: ...

    def predict_lead_time(
        self,
        t_min_k: float,
        t_max_k: float,
        oat_k: float,
        target_lo_k: float,
        target_hi_k: float,
        ramp_safety_factor: float,
    ) -> ThermalLeadTime: ...


@dataclass(frozen=True)
class ScheduleTelemetry:
    """Calibrated local schedule countdowns and flags for supervisory & RLS gating."""

    comfort_now: bool
    comfort_soon: bool
    is_calibrated: bool
    minutes_to_open: float | None
    minutes_to_lunch_end: float | None
    local_hour: int | None
    local_dow: int | None


class LocalScheduleClock:
    """Self-calibrating UTC-to-local schedule clock using cyclic hod/dow and comfort edges."""

    def __init__(
        self,
        morning_start_hour: int = 6,
        evening_start_hour: int = 19,
        step_minutes: int = STEP_MINUTES,
    ) -> None:
        self.morning_start_hour = int(morning_start_hour)
        self.evening_start_hour = int(evening_start_hour)
        self.step_minutes = int(step_minutes)
        self.reset()

    def reset(self) -> None:
        self.is_calibrated: bool = False
        self.tz_offset_min: int = 0
        self._seen_step: bool = False
        self._prev_comfort_soon: bool = False
        self._prev_comfort_now: bool = False

    @staticmethod
    def _decode_cyclic_int(
        sin_val: float | None, cos_val: float | None, period: int
    ) -> int | None:
        """Decode cyclic sin/cos pair using round() mod period to avoid float32 boundary wrap."""
        if sin_val is None or cos_val is None:
            return None
        s = float(sin_val)
        c = float(cos_val)
        if not (math.isfinite(s) and math.isfinite(c)) or (s == 0.0 and c == 0.0):
            return None
        angle = math.atan2(s, c)
        if angle < 0.0:
            angle += 2.0 * math.pi
        return int(round(period * angle / (2.0 * math.pi))) % period

    def update(
        self,
        comfort_now: bool,
        comfort_soon: bool,
        hod_sin: float | None,
        hod_cos: float | None,
        dow_sin: float | None,
        dow_cos: float | None,
        fallback_hour: int | None = None,
    ) -> ScheduleTelemetry:
        """Calibrate timezone offset on first true schedule rising edge and return local countdowns."""
        raw_min = self._decode_cyclic_int(hod_sin, hod_cos, 1440)
        raw_dow = self._decode_cyclic_int(dow_sin, dow_cos, 7)

        if self._seen_step and (not self.is_calibrated) and raw_min is not None:
            target_local_min: int | None = None
            if (not self._prev_comfort_soon) and comfort_soon:
                target_local_min = ((self.morning_start_hour - 1) % 24) * 60
            elif (not self._prev_comfort_now) and comfort_now:
                target_local_min = (self.morning_start_hour % 24) * 60
            if target_local_min is not None:
                raw_offset = ((target_local_min - raw_min + 720) % 1440) - 720
                self.tz_offset_min = int(round(raw_offset / 15.0)) * 15
                self.is_calibrated = True

        self._seen_step = True
        self._prev_comfort_soon = comfort_soon
        self._prev_comfort_now = comfort_now

        if self.is_calibrated and raw_min is not None:
            if raw_dow is not None:
                sim_week_min = raw_dow * 1440 + raw_min
                local_week_min = (sim_week_min + self.tz_offset_min) % 10080
                local_dow = int(local_week_min // 1440)
                local_min = int(local_week_min % 1440)
                minutes_to_open = (
                    0.0
                    if comfort_now
                    else float(
                        min(
                            ((d * 1440 + self.morning_start_hour * 60) - local_week_min) % 10080
                            for d in range(5)
                        )
                    )
                )
            else:
                local_dow = None
                local_min = (raw_min + self.tz_offset_min) % 1440
                minutes_to_open = (
                    0.0
                    if comfort_now
                    else float((self.morning_start_hour * 60 - local_min) % 1440)
                )
            local_hour = local_min // 60
            minutes_to_lunch_end = (
                float(min(60, 13 * 60 - local_min)) if 11 <= local_hour < 13 else None
            )
            return ScheduleTelemetry(
                comfort_now=comfort_now,
                comfort_soon=comfort_soon,
                is_calibrated=True,
                minutes_to_open=minutes_to_open,
                minutes_to_lunch_end=minutes_to_lunch_end,
                local_hour=local_hour,
                local_dow=local_dow,
            )

        return ScheduleTelemetry(
            comfort_now=comfort_now,
            comfort_soon=comfort_soon,
            is_calibrated=False,
            minutes_to_open=None,
            minutes_to_lunch_end=None,
            local_hour=fallback_hour,
            local_dow=raw_dow,
        )


class SupervisoryStateMachine:
    """Tracks daily occupancy state to cut empty-building conditioning and catch holidays/vacancies."""

    def __init__(
        self,
        cfg: PolicyConfig,
        morning_start_hour: int = 6,
        evening_start_hour: int = 19,
        step_minutes: int = STEP_MINUTES,
    ) -> None:
        self.cfg = cfg
        self.morning_start_hour = int(morning_start_hour)
        self.evening_start_hour = int(evening_start_hour)
        self.step_minutes = int(step_minutes)
        steps_per_hour = max(1, 60 // self.step_minutes)
        self.workday_steps = max(
            1, (self.evening_start_hour - self.morning_start_hour) * steps_per_hour
        )
        self.reset()

    def reset(self) -> None:
        self.prev_comfort_now = False
        self.steps_in_comfort = 0
        self.seen_occupant_today = False
        self.holiday_released_today = False
        self.vacancy_steps = 0
        self._is_normalized = False
        self._unocc_floor: float | None = None
        self.last_mode = SupervisoryMode.UNOCCUPIED_OFF

    def _is_occupied(
        self, num_occupants: float | None, comfort_now: bool = False
    ) -> bool | None:
        """Detect occupancy robustly whether normalized (neg floor) or raw (>= 0)."""
        if num_occupants is None:
            return None
        occ_val = float(num_occupants)
        if not np.isfinite(occ_val):
            return None

        if occ_val < -1e-4:
            self._is_normalized = True
            # Only latch an unknown normalization floor during non-work hours or at the standard C=125 zero floor.
            if not comfort_now or abs(occ_val - DEFAULT_EMPTY_NORM_FLOOR) < 1e-4:
                if self._unocc_floor is None or occ_val < self._unocc_floor:
                    self._unocc_floor = occ_val

        if not self._is_normalized:
            return occ_val > 1e-3

        if self._unocc_floor is not None:
            return (occ_val - self._unocc_floor) > 1e-4

        # Episode started mid-workday with negative normalized occupancy and no prior empty baseline:
        # treat values strictly above the C=125 zero floor as occupied; otherwise stay indeterminate.
        if occ_val > DEFAULT_EMPTY_NORM_FLOOR + 1e-4:
            return True
        return None

    def update(
        self,
        comfort_now: bool,
        comfort_soon: bool,
        num_occupants: float | None,
        lead_time_active: bool = False,
        hour: int | None = None,
        lunch_recovery_active: bool = False,
        lunch_guard_min_override: float | None = None,
        holiday_grace_min_override: float | None = None,
    ) -> SupervisoryMode:
        # Rising edge of scheduled workday resets daily holiday/occupancy counters.
        if comfort_now and not self.prev_comfort_now:
            self.steps_in_comfort = 0
            self.seen_occupant_today = False
            self.holiday_released_today = False
            self.vacancy_steps = 0
        self.prev_comfort_now = comfort_now

        occ_present = self._is_occupied(num_occupants, comfort_now=comfort_now)
        if occ_present is True:
            self.seen_occupant_today = True
            self.holiday_released_today = False
            self.vacancy_steps = 0

        if comfort_now:
            self.steps_in_comfort += 1
            cur_hour = (
                int(hour)
                if hour is not None
                else self.morning_start_hour + ((self.steps_in_comfort - 1) * self.step_minutes) // 60
            )
            grace_min = (
                float(self.cfg.holiday_grace_min)
                if holiday_grace_min_override is None
                else max(float(self.step_minutes), float(holiday_grace_min_override))
            )
            if (
                occ_present is False
                and not self.seen_occupant_today
                and self.steps_in_comfort * self.step_minutes >= grace_min
            ):
                self.holiday_released_today = True

            if self.holiday_released_today:
                mode = SupervisoryMode.HOLIDAY_RELEASE
            elif occ_present is False and self.seen_occupant_today:
                if 11 <= cur_hour <= 13:
                    self.vacancy_steps += 1
                    guard_min = (
                        float(self.cfg.lunch_guard_min)
                        if lunch_guard_min_override is None
                        else float(lunch_guard_min_override)
                    )
                    if (not lunch_recovery_active) and (
                        self.vacancy_steps * self.step_minutes <= guard_min
                    ):
                        mode = SupervisoryMode.LUNCH_VACANCY
                    else:
                        mode = SupervisoryMode.OCCUPIED
                elif cur_hour >= 14:
                    # Late-afternoon full departure: drop conditioning cleanly; cancels instantly on re-entry.
                    mode = SupervisoryMode.UNOCCUPIED_OFF
                else:
                    mode = SupervisoryMode.OCCUPIED
            else:
                remaining_min = (self.workday_steps - self.steps_in_comfort) * self.step_minutes
                if self.seen_occupant_today and 0 <= remaining_min <= self.cfg.coast_window_min:
                    mode = SupervisoryMode.PRE_DEPARTURE_COAST
                else:
                    mode = SupervisoryMode.OCCUPIED
        else:
            self.vacancy_steps = 0
            if occ_present is True:
                mode = SupervisoryMode.OCCUPIED
            elif comfort_soon or lead_time_active:
                mode = SupervisoryMode.PRE_CONDITIONING
            else:
                mode = SupervisoryMode.UNOCCUPIED_OFF

        self.last_mode = mode
        return mode
