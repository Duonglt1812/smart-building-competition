"""Online thermal identification and worst-zone pre-conditioning estimates."""

from __future__ import annotations

from math import inf, isfinite, log1p
from typing import TYPE_CHECKING

import numpy as np

from smart_buildings.baselines.g36_components import STEP_MINUTES

if TYPE_CHECKING:
    from smart_buildings.baselines.g36_components import ThermalLeadTime


_OAT_SCALE_K = 20.0
_THETA_PRIOR = np.array([0.0, 0.004 * _OAT_SCALE_K, 0.35, -0.35])
_LEAK = 0.005
_MIN_COV = 1e-4
_MAX_COV = 4.0
_MIN_ZONE_K, _MAX_ZONE_K = 200.0, 350.0
_MIN_OAT_K, _MAX_OAT_K = 180.0, 350.0
_WARMUP_MIN = 24 * 60.0
_STALE_MIN = 72 * 60.0
_EXCITATION_THRESHOLD = 0.10
_MIN_EXCITED_TRANSITIONS = 12
_MAX_READY_VARIANCE = 0.5
_MIN_LEAD_MIN = 15.0
_MAX_LEAD_MIN = 270


class OnlineThermalRLS:
    """Learn a four-parameter, five-minute thermal model for one episode."""

    def __init__(
        self,
        forget_lambda: float = 0.995,
        theta_prior: tuple[float, float, float, float] | None = None,
        idle_leak: float = _LEAK,
        bias_bound: float | None = None,
    ) -> None:
        if not 0.0 < forget_lambda <= 1.0:
            raise ValueError("forget_lambda must be in (0, 1]")
        self._forget_lambda = float(forget_lambda)
        self._theta_prior = (
            _THETA_PRIOR.copy() if theta_prior is None else np.asarray(theta_prior, dtype=float).copy()
        )
        self._idle_leak = float(idle_leak)
        self._bias_bound = None if bias_bound is None else float(bias_bound)
        self.reset()

    def reset(self) -> None:
        """Restore the prior and discard all episode data."""
        self._theta = self._theta_prior.copy()
        self._cov = np.eye(4)
        self._previous: tuple[float, float, float, float] | None = None
        self._elapsed_min: float | None = None
        self._active_count = [0, 0]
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
        """Record observation t and the final control signals for t to t+1.

        dt_min is the elapsed time since the previous call. The finished
        transition uses that call's OAT and controls, and the building-wide mean
        from both calls. The zone extrema may cover only the AHU's zones.
        """
        dt_min = float(dt_min)
        valid_dt = isfinite(dt_min) and dt_min > 0.0
        if self._elapsed_min is None:
            self._elapsed_min = 0.0
        elif valid_dt:
            self._elapsed_min = min(_WARMUP_MIN, self._elapsed_min + dt_min)
            for action_idx in range(2):
                age = self._active_age_min[action_idx] + dt_min
                self._active_age_min[action_idx] = min(_STALE_MIN, age)

        previous = self._previous
        self._previous = None
        if not (
            valid_dt
            and _MIN_ZONE_K <= t_min_k <= t_max_k <= _MAX_ZONE_K
            and _MIN_ZONE_K <= t_mean_k <= _MAX_ZONE_K
            and _MIN_OAT_K <= oat_k <= _MAX_OAT_K
            and 0.0 <= u_heat <= 1.0
            and 0.0 <= u_cool <= 1.0
        ):
            return

        mean_k = float(t_mean_k)
        self._previous = (mean_k, float(oat_k), float(u_heat), float(u_cool))
        if previous is None:
            return

        prev_mean_k, prev_oat_k, prev_heat, prev_cool = previous
        delta_k = mean_k - prev_mean_k
        if abs(delta_k) > dt_min:  # Reject changes greater than 1 K/min.
            self._previous = None
            return

        features = np.array(
            [1.0, (prev_oat_k - prev_mean_k) / _OAT_SCALE_K, prev_heat, prev_cool]
        )
        delta_per_step = delta_k / dt_min * STEP_MINUTES
        self._fit_transition(features, delta_per_step)
        for action_idx, effort in enumerate((prev_heat, prev_cool)):
            if effort >= _EXCITATION_THRESHOLD:
                self._active_count[action_idx] += 1
                self._active_age_min[action_idx] = 0.0

    def _fit_transition(self, features: np.ndarray, delta_per_step: float) -> None:
        projected = self._cov @ features
        denominator = self._forget_lambda + features @ projected
        gain = projected / denominator
        theta_unc = self._theta + gain * (delta_per_step - features @ self._theta)
        if features[2] < 0.05 and features[3] < 0.05:
            theta_unc = theta_unc + self._idle_leak * (self._theta_prior - theta_unc)

        # P and the outer product are symmetric. Work before division by
        # lambda so even small forgetting factors cannot overflow the spectrum.
        posterior = self._cov - np.outer(projected, projected) / denominator
        eigenvalues, eigenvectors = np.linalg.eigh(posterior)
        lower = _MIN_COV * self._forget_lambda
        upper = _MAX_COV * self._forget_lambda
        if 0.0 < lower <= eigenvalues[0] and eigenvalues[-1] <= upper:
            self._cov = posterior / self._forget_lambda
        else:
            bounded = np.clip(eigenvalues, 0.0, upper) / self._forget_lambda
            np.maximum(bounded, _MIN_COV, out=bounded)
            covariance = (eigenvectors * bounded) @ eigenvectors.T
            self._cov = (covariance + covariance.T) * 0.5

        b_lim = inf if self._bias_bound is None else self._bias_bound
        lo_bounds = (-b_lim, 0.0, 1e-4, -inf)
        hi_bounds = (b_lim, inf, inf, -1e-4)
        self._theta = _project_theta_metric(theta_unc, self._cov, lo_bounds, hi_bounds)

    def _direction_ready(self, action_idx: int) -> bool:
        coefficient_idx = action_idx + 2
        return (
            self._active_count[action_idx] >= _MIN_EXCITED_TRANSITIONS
            and self._cov[coefficient_idx, coefficient_idx] <= _MAX_READY_VARIANCE
            and self._active_age_min[action_idx] < _STALE_MIN
        )

    def predict_lead_time(
        self,
        t_min_k: float,
        t_max_k: float,
        oat_k: float,
        target_lo_k: float,
        target_hi_k: float,
        ramp_safety_factor: float,
    ) -> ThermalLeadTime:
        """Estimate minutes to the comfort band at full power and constant OAT."""
        # Resolve TV1's shared output type only for predictions. Identification
        # can run independently while the controller contract is being added.
        from smart_buildings.baselines.g36_components import ThermalLeadTime

        if (
            self._elapsed_min != _WARMUP_MIN
            or self._previous is None
            or not _MIN_ZONE_K <= t_min_k <= t_max_k <= _MAX_ZONE_K
            or not _MIN_ZONE_K <= target_lo_k <= target_hi_k <= _MAX_ZONE_K
            or not _MIN_OAT_K <= oat_k <= _MAX_OAT_K
            or not isfinite(ramp_safety_factor)
            or ramp_safety_factor <= 0.0
        ):
            return ThermalLeadTime(0.0, "none", False, None)

        heat_gap_k = float(target_lo_k) - float(t_min_k)
        cool_gap_k = float(t_max_k) - float(target_hi_k)
        heat_ready = self._direction_ready(0)
        cool_ready = self._direction_ready(1)
        if (
            (heat_gap_k > 0.0 and not heat_ready)
            or (cool_gap_k > 0.0 and not cool_ready)
            or not (heat_ready or cool_ready)
        ):
            return ThermalLeadTime(0.0, "none", False, None)

        bias, scaled_exchange, heat_gain, cool_gain = map(float, self._theta)
        exchange = scaled_exchange / _OAT_SCALE_K
        tau_min = _thermal_time_constant(exchange)
        if heat_gap_k <= 0.0 and cool_gap_k <= 0.0:
            return ThermalLeadTime(0.0, "none", True, tau_min)

        heat_min = cool_min = 0.0
        if heat_gap_k > 0.0:
            heat_min = _rollout_minutes(
                float(t_min_k),
                float(oat_k),
                float(target_lo_k),
                exchange,
                bias + heat_gain,
                1,
            )
        if cool_gap_k > 0.0:
            cool_min = _rollout_minutes(
                float(t_max_k),
                float(oat_k),
                float(target_hi_k),
                exchange,
                bias + cool_gain,
                -1,
            )

        if (heat_min, heat_gap_k) >= (cool_min, cool_gap_k):
            direction, raw_min = "heat", heat_min
        else:
            direction, raw_min = "cool", cool_min
        lead_min = min(
            _MAX_LEAD_MIN, max(_MIN_LEAD_MIN, raw_min * float(ramp_safety_factor))
        )
        return ThermalLeadTime(float(lead_min), direction, True, tau_min)


def _project_theta_metric(
    theta_unc: np.ndarray,
    cov_post: np.ndarray,
    lower: tuple[float, float, float, float],
    upper: tuple[float, float, float, float],
) -> np.ndarray:
    """Solve exact 4D cov_post^{-1} box-QP so active constraints preserve RLS descent."""
    lo_arr = np.asarray(lower, dtype=np.float64)
    hi_arr = np.asarray(upper, dtype=np.float64)
    viol_lo = theta_unc < lo_arr
    viol_hi = theta_unc > hi_arr
    n_viol = int(viol_lo.sum() + viol_hi.sum())
    if n_viol == 0:
        return theta_unc

    # Fast exact KKT path for 1 violated coordinate: x = theta_unc - ((theta_k - b_k) / P_kk) * P[:, k].
    if n_viol == 1:
        k = int(np.argmax(viol_lo | viol_hi))
        b_k = lo_arr[k] if viol_lo[k] else hi_arr[k]
        p_kk = float(cov_post[k, k])
        if p_kk > 1e-12:
            cand = theta_unc - ((float(theta_unc[k]) - float(b_k)) / p_kk) * cov_post[:, k]
            cand[k] = float(b_k)
            if np.all(cand >= lo_arr - 1e-12) and np.all(cand <= hi_arr + 1e-12):
                return np.clip(cand, lo_arr, hi_arr)

    prec = np.linalg.inv(cov_post)
    prec = 0.5 * (prec + prec.T)
    bias_opts: list[tuple[bool, float]] = [(False, 0.0)]
    if isfinite(lower[0]):
        bias_opts.append((True, lower[0]))
    if isfinite(upper[0]):
        bias_opts.append((True, upper[0]))

    best_x: np.ndarray | None = None
    best_obj = inf
    for b_act, b_val in bias_opts:
        for mask in range(8):
            active: list[int] = [0] if b_act else []
            free: list[int] = [] if b_act else [0]
            cand = np.empty(4, dtype=np.float64)
            if b_act:
                cand[0] = b_val
            for bit, (idx, val) in enumerate(((1, lower[1]), (2, lower[2]), (3, upper[3]))):
                if (mask >> bit) & 1:
                    active.append(idx)
                    cand[idx] = val
                else:
                    free.append(idx)
            if free:
                if active:
                    p_ff = prec[np.ix_(free, free)]
                    p_fa = prec[np.ix_(free, active)]
                    rhs = p_ff @ theta_unc[free] - p_fa @ (cand[active] - theta_unc[active])
                    cand[free] = np.linalg.solve(p_ff, rhs)
                else:
                    cand[:] = theta_unc
            if (
                cand[0] >= lower[0] - 1e-12
                and cand[0] <= upper[0] + 1e-12
                and cand[1] >= lower[1] - 1e-12
                and cand[2] >= lower[2] - 1e-12
                and cand[3] <= upper[3] + 1e-12
            ):
                cand[0] = min(upper[0], max(lower[0], cand[0]))
                cand[1] = max(lower[1], cand[1])
                cand[2] = max(lower[2], cand[2])
                cand[3] = min(upper[3], cand[3])
                diff = cand - theta_unc
                obj = float(diff @ prec @ diff)
                if obj < best_obj:
                    best_obj = obj
                    best_x = cand
    return best_x if best_x is not None else np.clip(theta_unc, lo_arr, hi_arr)


def _rollout_minutes(
    temp_k: float,
    oat_k: float,
    target_k: float,
    exchange: float,
    driven_drift: float,
    sign: int,
) -> float:
    """Return the first five-minute boundary past the target, or infinity."""
    for minute in range(STEP_MINUTES, _MAX_LEAD_MIN + 1, STEP_MINUTES):
        temp_k += driven_drift + exchange * (oat_k - temp_k)
        if sign * (temp_k - target_k) >= 0.0:
            return float(minute)
    return inf


def _thermal_time_constant(exchange: float) -> float | None:
    """Convert the five-minute retention factor 1 - exchange into minutes."""
    if not 0.0 < exchange < 1.0:
        return None
    tau_min = -STEP_MINUTES / log1p(-exchange)
    return tau_min if isfinite(tau_min) else None
