"""Online thermal identification and pre-conditioning estimates for one AHU."""

from __future__ import annotations

from math import isfinite, log1p
from typing import Literal

import numpy as np

from smart_buildings.baselines.g36_components import STEP_MINUTES, ThermalLeadTime

_OAT_SCALE_K = 20.0
# Physics-based starting values per five minutes. The OAT regressor is scaled
# so the four entries of the regression vector have comparable magnitudes.
_THETA_PRIOR = np.array([0.0, 0.004 * _OAT_SCALE_K, 0.35, -0.35])
_THETA_MIN = np.array([-0.5, 0.0, 1e-4, -3.0])
_THETA_MAX = np.array([0.5, 0.2 * _OAT_SCALE_K, 3.0, -1e-4])
_LEAK = 0.005
_COV_MIN = 1e-4
_COV_MAX = 4.0
_READY_VARIANCE = 0.5
_IDLE_EFFORT = 0.05
_ACTIVE_EFFORT = 0.10
_MIN_ACTIVE_SAMPLES = 12
_WARMUP_MIN = 24 * 60
_STALE_MIN = 72 * 60
_MIN_SENSOR_K = 150.0
_MAX_SENSOR_K = 400.0
_MAX_CHANGE_K_PER_MIN = 1.0
_MIN_LEAD_MIN = 15.0
_MAX_LEAD_MIN = 270.0

_NOT_READY = ThermalLeadTime(0.0, "none", False, None)


class OnlineThermalRLS:
    """Fit one four-parameter temperature model for the zones served by an AHU."""

    def __init__(self, forget_lambda: float = 0.995) -> None:
        if not 0.0 < forget_lambda <= 1.0:
            raise ValueError("forget_lambda must be in (0, 1]")
        self._forget_lambda = float(forget_lambda)
        self.reset()

    def reset(self) -> None:
        """Restore the physical prior and discard all episode history."""
        self._theta = _THETA_PRIOR.copy()
        self._cov = np.eye(_THETA_PRIOR.size) * _COV_MAX
        self._previous: tuple[float, float, float, float] | None = None
        self._elapsed_min: float | None = None
        self._active_samples = [0, 0]
        self._active_age_min = [_STALE_MIN, _STALE_MIN]

    def update(
        self,
        t_min_k: float,
        t_max_k: float,
        t_mean_k: float,
        oat_k: float,
        u_heat: float,
        u_cool: float,
        dt_min: float = 5.0,
    ) -> None:
        """Pair the last command with the newly observed mean temperature change.

        At time t, pass the temperatures observed at t and the effort applied
        over t to t+1. dt_min is the time elapsed since the preceding call.
        """
        if not isfinite(dt_min) or dt_min <= 0.0:
            self._previous = None
            return
        if self._elapsed_min is None:
            self._elapsed_min = 0.0
        else:
            self._elapsed_min = min(_WARMUP_MIN, self._elapsed_min + dt_min)
            for i in range(len(self._active_age_min)):
                self._active_age_min[i] = min(_STALE_MIN, self._active_age_min[i] + dt_min)

        if not (
            _MIN_SENSOR_K <= t_min_k <= t_mean_k <= t_max_k <= _MAX_SENSOR_K
            and _MIN_SENSOR_K <= oat_k <= _MAX_SENSOR_K
            and 0.0 <= u_heat <= 1.0
            and 0.0 <= u_cool <= 1.0
        ):
            self._previous = None
            return

        previous = self._previous
        self._previous = (float(t_mean_k), float(oat_k), float(u_heat), float(u_cool))
        if previous is None:
            return

        prev_temp, prev_oat, prev_heat, prev_cool = previous
        delta = float(t_mean_k) - prev_temp
        if abs(delta) > _MAX_CHANGE_K_PER_MIN * dt_min:
            self._previous = None
            return
        delta_per_step = delta / dt_min * STEP_MINUTES
        features = np.array([1.0, (prev_oat - prev_temp) / _OAT_SCALE_K, prev_heat, prev_cool])
        projected = self._cov @ features
        denom = self._forget_lambda + features @ projected
        self._theta += projected * ((delta_per_step - features @ self._theta) / denom)
        if max(prev_heat, prev_cool) < _IDLE_EFFORT:
            self._theta += _LEAK * (_THETA_PRIOR - self._theta)
        np.clip(self._theta, _THETA_MIN, _THETA_MAX, out=self._theta)

        # Apply the spectral bounds before dividing by lambda to keep the
        # covariance finite even for very small positive forgetting factors.
        cov_numerator = self._cov - np.outer(projected, projected / denom)
        eigvals, basis = np.linalg.eigh(cov_numerator)
        cap = _COV_MAX * self._forget_lambda
        if eigvals[0] < _COV_MIN * self._forget_lambda or eigvals[-1] > cap:
            eigvals = np.clip(eigvals, 0.0, cap) / self._forget_lambda
            self._cov = (basis * np.maximum(eigvals, _COV_MIN)) @ basis.T
        else:
            self._cov = cov_numerator / self._forget_lambda

        for i, effort in enumerate((prev_heat, prev_cool)):
            if effort >= _ACTIVE_EFFORT:
                if self._active_age_min[i] == _STALE_MIN:
                    self._active_samples[i] = 0
                self._active_samples[i] += 1
                self._active_age_min[i] = 0.0

    def predict_lead_time(
        self,
        t_min_k: float,
        t_max_k: float,
        oat_k: float,
        target_lo_k: float,
        target_hi_k: float,
        ramp_safety_factor: float,
    ) -> ThermalLeadTime:
        """Estimate time at full effort with fixed OAT, or request the v2.1 fallback."""
        if (
            self._previous is None
            or self._elapsed_min != _WARMUP_MIN
            or not _MIN_SENSOR_K <= t_min_k <= t_max_k <= _MAX_SENSOR_K
            or not _MIN_SENSOR_K <= oat_k <= _MAX_SENSOR_K
            or not _MIN_SENSOR_K <= target_lo_k <= target_hi_k <= _MAX_SENSOR_K
            or not isfinite(ramp_safety_factor)
            or ramp_safety_factor <= 0.0
        ):
            return _NOT_READY

        need_heat = t_min_k < target_lo_k
        need_cool = t_max_k > target_hi_k
        heat_ready = self._direction_ready(0)
        cool_ready = self._direction_ready(1)
        if (need_heat and not heat_ready) or (need_cool and not cool_ready):
            return _NOT_READY
        if not (heat_ready or cool_ready):
            return _NOT_READY

        bias, oat_gain, heat_gain, cool_gain = map(float, self._theta)
        oat_gain /= _OAT_SCALE_K
        tau_min = -STEP_MINUTES / log1p(-oat_gain) if oat_gain > 0.0 else None
        if tau_min is not None and not isfinite(tau_min):
            tau_min = None
        if not (need_heat or need_cool):
            return ThermalLeadTime(0.0, "none", True, tau_min)

        # In a mixed-load AHU, arbitrate by the longer recovery and use the
        # larger temperature deficit as a tie-breaker when both hit the cap.
        heat_min = (
            self._rollout(t_min_k, target_lo_k, oat_k, bias + heat_gain, oat_gain)
            if need_heat else 0.0
        )
        cool_min = (
            self._rollout(t_max_k, target_hi_k, oat_k, bias + cool_gain, oat_gain)
            if need_cool else 0.0
        )
        direction: Literal["heat", "cool"]
        if (heat_min, target_lo_k - t_min_k) >= (cool_min, t_max_k - target_hi_k):
            direction, lead_min = "heat", heat_min
        else:
            direction, lead_min = "cool", cool_min
        if lead_min < _MAX_LEAD_MIN:
            lead_min = max(_MIN_LEAD_MIN, min(_MAX_LEAD_MIN, lead_min * ramp_safety_factor))
        return ThermalLeadTime(lead_min, direction, True, tau_min)

    def _direction_ready(self, action_idx: int) -> bool:
        return (
            self._active_samples[action_idx] >= _MIN_ACTIVE_SAMPLES
            and self._active_age_min[action_idx] < _STALE_MIN
            and float(self._cov[action_idx + 2, action_idx + 2]) <= _READY_VARIANCE
        )

    @staticmethod
    def _rollout(
        temperature: float, target: float, oat: float, offset: float, oat_gain: float
    ) -> float:
        sign = 1.0 if target > temperature else -1.0
        for minute in range(0, int(_MAX_LEAD_MIN), STEP_MINUTES):
            progress = sign * (offset + oat_gain * (oat - temperature))
            remaining = sign * (target - temperature)
            if progress <= 0.0:
                break
            if progress >= remaining:
                return minute + STEP_MINUTES * remaining / progress
            temperature += sign * progress
        return _MAX_LEAD_MIN
