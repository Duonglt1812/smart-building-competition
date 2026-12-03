"""Supervisory control building blocks and shared configuration for v2+ HVAC policies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Literal

import numpy as np

STEP_MINUTES = 5
DEFAULT_OCC_NORM_CONSTANT = 125.0
DEFAULT_EMPTY_NORM_FLOOR = -DEFAULT_OCC_NORM_CONSTANT / (DEFAULT_OCC_NORM_CONSTANT + 1.0)


class SupervisoryMode(str, Enum):
    """Daily operating regime determined by occupancy and schedule telemetry."""

    UNOCCUPIED_OFF = "unoccupied_off"
    HOLIDAY_RELEASE = "holiday_release"
    LUNCH_VACANCY = "lunch_vacancy"
    PRE_CONDITIONING = "pre_conditioning"
    OCCUPIED = "occupied"
    PRE_DEPARTURE_COAST = "pre_departure_coast"


@dataclass(frozen=True)
class ThermalLeadTime:
    """Per-AHU pre-conditioning estimate. Use the baseline when is_ready is false."""

    lead_time_min: float
    direction: Literal["heat", "cool", "none"]
    is_ready: bool
    est_tau_min: float | None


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
    coast_window_min: int = 10
    # Block 2: ASHRAE G36
    small_zone_boost: float = 0.10
    damper_full_k: float = 1.20
    reheat_full_k: float = 1.20
    max_heat_damper: float = 1.00
    cool_gain: float = 3.00
    kp_ahu: float = 0.60
    ki_ahu: float = 0.35
    damper_starve_thresh: float = 0.85
    p_step_up: float = 0.08
    p_step_down: float = 0.04
    reheat_expand_thresh: float = 0.65
    hws_min_frac: float = 0.75
    hws_hyst_k: float = 0.40
    precool_tou_delta_k: float = 0.50
    # Block 3: Online RLS (integrated in Step 1.5 / 2.3)
    rls_forget_lambda: float = 0.995
    ramp_safety_factor: float = 1.05

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PolicyConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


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
            if (
                occ_present is False
                and not self.seen_occupant_today
                and self.steps_in_comfort * self.step_minutes >= self.cfg.holiday_grace_min
            ):
                self.holiday_released_today = True

            if self.holiday_released_today:
                mode = SupervisoryMode.HOLIDAY_RELEASE
            elif occ_present is False and self.seen_occupant_today:
                if 11 <= cur_hour <= 13:
                    self.vacancy_steps += 1
                    if self.vacancy_steps * self.step_minutes <= self.cfg.lunch_guard_min:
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
