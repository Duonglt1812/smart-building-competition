"""Online thermal identification and worst-zone pre-conditioning estimates."""

from __future__ import annotations

from math import fsum, inf, isfinite, log1p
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

        return _predict_ready_lead_time(
            self._theta, t_min_k, t_max_k, oat_k, target_lo_k, target_hi_k,
            ramp_safety_factor, ThermalLeadTime,
        )


class _BankThermalRLS(OnlineThermalRLS):
    """Reuse scalar transition validation/readiness; defer the small matrix fit."""

    def reset(self) -> None:
        super().reset()
        self._pending_transition: tuple[np.ndarray, float] | None = None

    def _fit_transition(self, features: np.ndarray, delta_per_step: float) -> None:
        self._pending_transition = (features, delta_per_step)


class PerAHUThermalBank:
    """Episode-local thermal models in the controller's fixed AHU order.

    Temperatures and efforts have shape [K]; OAT, prediction targets and sf
    accept scalars or [K]. All temperatures are Kelvin and dt_min is minutes.
    Unlike the legacy global estimator, each mean MUST describe the same fixed
    zone group as its extrema. Use NaN for an empty group or missing sensor;
    never silently change the group by dropping invalid zones.

    Call predict_ahu_leads with observation t before choosing action t. After
    HWS commands and action clipping, call update_all exactly once with that
    observation and FINAL efforts for t -> t+1. This fits the previous pair,
    using its OAT and efforts. Predictions do not advance learning or clocks.
    Intervals above max_gap_min break the pair but seed the current sample.
    Increase that limit only when the previous command was held throughout a
    known interval. Reset/recreate the bank when zone membership changes.

    Defaults match TransferPolicy at main@6f7baf5, not OnlineThermalRLS's generic
    defaults. Weak heat/cool gains may borrow a precision-weighted building
    prior from locally ready peers. Bias/exchange remain local. Sharing never
    changes covariance, excitation counts or readiness and never crosses reset.
    """

    def __init__(
        self,
        n_ahu: int,
        *,
        forget_lambda: float = 0.9985,
        theta_prior: tuple[float, float, float, float] = (0.0, 0.05, 0.08, -0.08),
        idle_leak: float = 0.0005,
        bias_bound: float | None = 0.08,
        share_prior: bool = True,
        sharing_strength: float = 0.0005,
        max_gap_min: float = float(STEP_MINUTES),
    ) -> None:
        if isinstance(n_ahu, (bool, np.bool_)) or not isinstance(n_ahu, (int, np.integer)) or n_ahu < 1:
            raise ValueError("n_ahu must be a positive integer")
        prior = np.asarray(theta_prior, dtype=np.float64)
        if prior.shape != (4,) or not np.isfinite(prior).all():
            raise ValueError("theta_prior must contain four finite scaled coefficients")
        if not isfinite(idle_leak) or not 0.0 <= idle_leak <= 1.0:
            raise ValueError("idle_leak must be in [0, 1]")
        if bias_bound is not None and (not isfinite(bias_bound) or bias_bound < 0.0):
            raise ValueError("bias_bound must be finite and nonnegative, or None")
        if (bias_bound is not None and abs(prior[0]) > bias_bound) or not (
            0.0 <= prior[1] < _OAT_SCALE_K and prior[2] >= 1e-4 and prior[3] <= -1e-4
        ):
            raise ValueError("theta_prior violates the physical bounds")
        if not isfinite(sharing_strength) or not 0.0 <= sharing_strength <= 1.0:
            raise ValueError("sharing_strength must be in [0, 1]")
        if not isfinite(max_gap_min) or max_gap_min <= 0.0:
            raise ValueError("max_gap_min must be finite and positive")
        self._n_ahu = int(n_ahu)
        self._share_prior = bool(share_prior)
        self._sharing_strength = float(sharing_strength)
        self._max_gap_min = float(max_gap_min)
        self._models = tuple(
            _BankThermalRLS(forget_lambda, prior, idle_leak, bias_bound)
            for _ in range(self._n_ahu)
        )
        limit = inf if bias_bound is None else float(bias_bound)
        self._lower = np.array([-limit, 0.0, 1e-4, -inf])
        self._upper = np.array([limit, inf, inf, -1e-4])
        self.reset()

    @property
    def n_ahu(self) -> int:
        return self._n_ahu

    @property
    def theta_scaled(self) -> np.ndarray:
        """Copy [K,4] of [bias, 20*exchange, heat_gain, cool_gain] per 5 min."""
        return self._theta_state.copy()

    @property
    def theta_physical(self) -> np.ndarray:
        """Copy [K,4] for delta_T = bias + exchange*(OAT-T) + heat*u_h + cool*u_c."""
        theta = self.theta_scaled
        theta[:, 1] /= _OAT_SCALE_K
        return theta

    def reset(self) -> None:
        """Discard all episode history, borrowed priors and diagnostic counters."""
        for model in self._models:
            model.reset()
        self._theta_state = np.stack([model._theta for model in self._models])
        self._cov_state = np.stack([model._cov for model in self._models])
        self._bind_state(range(self.n_ahu))
        self._latest_valid = np.zeros(self.n_ahu, dtype=bool)
        self._valid_observations = np.zeros(self.n_ahu, dtype=np.int64)
        self._fitted_transitions = np.zeros(self.n_ahu, dtype=np.int64)
        self._prior_source = np.full((self.n_ahu, 2), "physical", dtype="U8")
        self._donor_count = np.zeros((self.n_ahu, 2), dtype=np.int64)
        self._predictable = np.zeros(self.n_ahu, dtype=bool)
        self._prediction_ready = np.zeros((self.n_ahu, 2), dtype=bool)

    def _bind_state(self, indices) -> None:
        # Disjoint rows: no pair of AHUs shares writable elements. Keeping the
        # backing arrays contiguous avoids repeated stacking in prior sharing.
        for i in indices:
            self._models[i]._theta = self._theta_state[i]
            self._models[i]._cov = self._cov_state[i]

    def _vector(self, value, name: str, *, broadcast: bool = False) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if broadcast and array.ndim == 0:
            return np.full(self.n_ahu, float(array))
        if array.shape != (self.n_ahu,):
            raise ValueError(f"{name} must have shape ({self.n_ahu},)" + (" or be scalar" if broadcast else ""))
        return array

    def update_all(
        self, ahu_t_min, ahu_t_max, ahu_t_mean, ahu_oat,
        ahu_u_heat, ahu_u_cool, dt_min: float = 5.0,
    ) -> None:
        """Record obs/action t and fit t-1 -> t; invalid rows break only their pair.

        Shape errors fail before any state changes. Invalid sensor/effort rows
        still advance elapsed/stale clocks for a finite positive dt. A gap is
        never fitted using a fabricated five-minute interval.
        """
        t_min = self._vector(ahu_t_min, "ahu_t_min")
        t_max = self._vector(ahu_t_max, "ahu_t_max")
        mean = self._vector(ahu_t_mean, "ahu_t_mean")
        oat = self._vector(ahu_oat, "ahu_oat", broadcast=True)
        heat = self._vector(ahu_u_heat, "ahu_u_heat")
        cool = self._vector(ahu_u_cool, "ahu_u_cool")
        dt = float(dt_min)
        valid_dt = isfinite(dt) and dt > 0.0
        # All range/effort/dt checks already live in the reused scalar update.
        # The bank only adds its stricter same-zone-group mean contract.
        valid_mean = (t_min <= mean) & (mean <= t_max)
        fitted = np.zeros(self.n_ahu, dtype=bool)
        for i, model in enumerate(self._models):
            if valid_dt and dt > self._max_gap_min:
                model._previous = None
            previous = model._previous
            # The scalar estimator owns validation, elapsed time, jump rejection
            # and excitation accounting. A NaN mean also rejects an invalid group.
            model.update(t_min[i], t_max[i], mean[i] if valid_mean[i] else np.nan,
                         oat[i], heat[i], cool[i], dt)
            self._latest_valid[i] = model._previous is not None
            fitted[i] = previous is not None and model._previous is not None
        self._valid_observations += self._latest_valid
        self._fitted_transitions += fitted
        self._fit_pending()
        self._share_gains(fitted)

    def _fit_pending(self) -> None:
        """Batch the unchanged RLS/eigensystem algebra; reuse exact scalar QP.

        Only 4x4 linear algebra is batched. Each model retains its own sensors,
        history, covariance and excitation clocks. Scalar-oracle tests guard
        equivalence with sharing disabled, including active constraints.
        """
        indices = [i for i, model in enumerate(self._models) if model._pending_transition is not None]
        if not indices:
            return
        models = [self._models[i] for i in indices]
        if len(models) == 1 or models[0]._forget_lambda < 1e-4:
            # Tiny forgetting factors amplify rounding in nearly singular
            # updates. Preserve the scalar reference for this non-default case.
            for i, model in zip(indices, models):
                OnlineThermalRLS._fit_transition(model, *model._pending_transition)
                self._theta_state[i] = model._theta
                self._cov_state[i] = model._cov
                model._pending_transition = None
            self._bind_state(indices)
            return
        features = np.stack([model._pending_transition[0] for model in models])
        delta = np.array([model._pending_transition[1] for model in models])
        full_batch = len(indices) == self.n_ahu
        covariance = self._cov_state if full_batch else self._cov_state[indices]
        theta = self._theta_state.copy() if full_batch else self._theta_state[indices]
        forget = models[0]._forget_lambda
        projected = (covariance @ features[:, :, None])[:, :, 0]
        denominator = forget + (features * projected).sum(axis=1)
        gain = projected / denominator[:, None]
        theta += gain * (delta - (features * theta).sum(axis=1))[:, None]
        idle = (features[:, 2] < .05) & (features[:, 3] < .05)
        if idle.any():
            theta[idle] += models[0]._idle_leak * (models[0]._theta_prior - theta[idle])
        posterior = covariance - (projected[:, :, None] * projected[:, None, :]) / denominator[:, None, None]
        values, vectors = np.linalg.eigh(posterior)
        lower, upper = _MIN_COV * forget, _MAX_COV * forget
        inside = (lower > 0.0) & (values[:, 0] >= lower) & (values[:, -1] <= upper)
        if inside.all():
            covariance = posterior / forget
        else:
            # Batch reconstruction avoids repeated advanced-index copies when
            # idle AHUs' unexcited variances sit on the spectral ceiling.
            bounded = np.clip(values, 0.0, upper) / forget
            np.maximum(bounded, _MIN_COV, out=bounded)
            repaired = (vectors * bounded[:, None, :]) @ vectors.swapaxes(1, 2)
            covariance = np.where(inside[:, None, None], posterior / forget,
                                  (repaired + repaired.swapaxes(1, 2)) * .5)
        feasible = ((theta >= self._lower) & (theta <= self._upper)).all(axis=1)
        for j in np.flatnonzero(~feasible):
            theta[j] = _project_theta_metric(theta[j], covariance[j], self._lower, self._upper)
        if full_batch:
            self._theta_state[:] = theta
            self._cov_state[:] = covariance
        else:
            self._theta_state[indices] = theta
            self._cov_state[indices] = covariance
        for model in models:
            model._pending_transition = None

    def _ready_directions(self) -> np.ndarray:
        return np.array([
            [self._latest_valid[i] and 0.0 <= model._theta[1] < _OAT_SCALE_K
             and model._elapsed_min == _WARMUP_MIN
             and model._direction_ready(d) for d in range(2)]
            for i, model in enumerate(self._models)
        ], dtype=bool)

    def _share_gains(self, fitted: np.ndarray) -> None:
        ready = self._ready_directions()
        self._prediction_ready = ready
        self._predictable = ready.any(axis=1)
        self._prior_source[:] = np.where(ready, "local", "physical")
        self._prior_source[~self._latest_valid] = "invalid"
        self._donor_count.fill(0)
        if not self._share_prior or self._sharing_strength == 0.0 or self.n_ahu == 1:
            return
        if not ready.any() or not (fitted[:, None] & ~ready).any():
            return
        # Snapshot before applying any anchors: no same-step donor cascade and
        # no dependence on AHU iteration order. Covariance/history stay private.
        # For K<=9, scalar reductions are cheaper than allocating many tiny
        # confidence/weight matrices. fsum also makes donor order immaterial.
        centers = []
        for d in range(2):
            j = d + 2
            donors = [(1.0 / float(model._cov[j, j]), float(model._theta[j]))
                      for i, model in enumerate(self._models) if ready[i, d]]
            center = (fsum(w * gain for w, gain in donors) / fsum(w for w, _ in donors)
                      if donors else None)
            centers.append((center, len(donors)))
        for i, model in enumerate(self._models):
            if not fitted[i]:
                continue
            for d, (center, donor_count) in enumerate(centers):
                if ready[i, d] or center is None:
                    continue
                j = d + 2
                confidence = 0.0
                if model._active_count[d] and model._active_age_min[d] < _STALE_MIN:
                    confidence = min(1.0, model._active_count[d] / _MIN_EXCITED_TRANSITIONS) * min(
                        1.0, _MAX_READY_VARIANCE / float(model._cov[j, j])
                    )
                strength = self._sharing_strength * (1.0 - confidence)
                if strength > 0.0:
                    model._theta[j] += strength * (center - float(model._theta[j]))
                    self._prior_source[i, d] = "shared"
                    self._donor_count[i, d] = donor_count
        # Only weak recipients are changed, so self is never a donor. The
        # coordinate-wise convex gain mixture stays inside the physical box;
        # local RLS updates still use the original P^-1 metric projection.

    def predict_ahu_leads(
        self, ahu_t_min, ahu_t_max, ahu_oat, target_lo, target_hi, sf,
    ) -> list[ThermalLeadTime]:
        """Return K independent leads; is_ready=False requests per-AHU fallback.

        Module leads retain 15..270 min bounds; TV1 applies its controller caps
        (heat 45 / cool 120 min) and schedule/frost/occupied protection. A ready
        in-band AHU returns direction='none', lead=0 and must not wake peers.
        """
        from smart_buildings.baselines.g36_components import ThermalLeadTime

        t_min = self._vector(ahu_t_min, "ahu_t_min")
        t_max = self._vector(ahu_t_max, "ahu_t_max")
        oat = self._vector(ahu_oat, "ahu_oat", broadcast=True)
        lo = self._vector(target_lo, "target_lo", broadcast=True)
        hi = self._vector(target_hi, "target_hi", broadcast=True)
        safety = self._vector(sf, "sf", broadcast=True)
        fallback = ThermalLeadTime(0.0, "none", False, None)
        eligible = (
            self._predictable & (_MIN_ZONE_K <= t_min) & (t_min <= t_max)
            & (t_max <= _MAX_ZONE_K) & (_MIN_ZONE_K <= lo) & (lo <= hi)
            & (hi <= _MAX_ZONE_K) & (_MIN_OAT_K <= oat) & (oat <= _MAX_OAT_K)
            & np.isfinite(safety) & (safety > 0.0)
            & ((lo <= t_min) | self._prediction_ready[:, 0])
            & ((t_max <= hi) | self._prediction_ready[:, 1])
        )
        return [
            _predict_ready_lead_time(model._theta, t_min[i], t_max[i], oat[i],
                                     lo[i], hi[i], safety[i], ThermalLeadTime)
            if eligible[i]
            else fallback
            for i, model in enumerate(self._models)
        ]

    def diagnostics(self) -> dict[str, np.ndarray]:
        """Detached snapshots for logs/tests/MPC; never call on a latency path."""
        return {
            "theta_scaled": self.theta_scaled,
            "theta_physical": self.theta_physical,
            "covariance": self._cov_state.copy(),
            "ready_by_direction": self._ready_directions(),
            "elapsed_min": np.array([model._elapsed_min or 0.0 for model in self._models]),
            "excited_transitions": np.array([model._active_count for model in self._models]),
            "active_age_min": np.array([model._active_age_min for model in self._models]),
            "latest_valid": self._latest_valid.copy(),
            "valid_observations": self._valid_observations.copy(),
            "fitted_transitions": self._fitted_transitions.copy(),
            "prior_source": self._prior_source.copy(),
            "donor_count": self._donor_count.copy(),
        }


def _predict_ready_lead_time(
    theta: np.ndarray, t_min_k: float, t_max_k: float, oat_k: float,
    target_lo_k: float, target_hi_k: float, ramp_safety_factor: float,
    lead_type: type[ThermalLeadTime],
) -> ThermalLeadTime:
    """Shared unchanged rollout after caller validates sensors and readiness."""
    heat_gap_k = float(target_lo_k) - float(t_min_k)
    cool_gap_k = float(t_max_k) - float(target_hi_k)
    bias, scaled_exchange, heat_gain, cool_gain = map(float, theta)
    exchange = scaled_exchange / _OAT_SCALE_K
    tau_min = _thermal_time_constant(exchange)
    if heat_gap_k <= 0.0 and cool_gap_k <= 0.0:
        return lead_type(0.0, "none", True, tau_min)
    heat_min = cool_min = 0.0
    if heat_gap_k > 0.0:
        heat_min = _rollout_minutes(float(t_min_k), float(oat_k), float(target_lo_k),
                                    exchange, bias + heat_gain, 1)
    if cool_gap_k > 0.0:
        cool_min = _rollout_minutes(float(t_max_k), float(oat_k), float(target_hi_k),
                                    exchange, bias + cool_gain, -1)
    if (heat_min, heat_gap_k) >= (cool_min, cool_gap_k):
        direction, raw_min = "heat", heat_min
    else:
        direction, raw_min = "cool", cool_min
    lead_min = min(_MAX_LEAD_MIN, max(_MIN_LEAD_MIN, raw_min * float(ramp_safety_factor)))
    return lead_type(float(lead_min), direction, True, tau_min)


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
