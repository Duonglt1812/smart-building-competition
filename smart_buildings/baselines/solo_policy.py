"""Personal economic action control, composed with the frozen v3.2 controller.

No simulator, reward, schedule, estimator or final-action rewriting. The only
controller extension adjusts occupied coasting thresholds before action emission.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from smart_buildings.baselines.economic_mpc import EconomicPlannerConfig, GreyBoxEconomicPlanner
from smart_buildings.baselines.g36_components import PolicyConfig
from smart_buildings.baselines.transfer_policy import TransferPolicy

BASELINE_SHA = "c3aaa291888149f71a4e0523c34acbdba6e46b01"
CANDIDATES = ("s0", "a", "b", "h", "w")


class SoloPolicy(TransferPolicy):
    """A: guarded coasting; B: economic config; H/W: HWS reset.

    `enabled=False` and candidate s0 reproduce TransferPolicy defaults exactly.
    A projects every zone's passive temperature two five-minute steps ahead
    using the existing, locally ready RLS coefficients. Worst adverse drift
    increases the coast/wake margins. No learned data means baseline thresholds.
    """

    def __init__(
        self, building_meta_data: dict[str, Any], action_spec: Any,
        *, candidate: str = "s0", enabled: bool = True,
    ) -> None:
        if candidate not in CANDIDATES:
            raise ValueError(f"Unknown solo candidate: {candidate}")
        self.candidate = candidate if enabled else "s0"
        self.solo_coast_enabled = self.candidate == "a"
        planner = None
        if self.candidate == "b":
            planner = GreyBoxEconomicPlanner(EconomicPlannerConfig(
                oa_heat_pa_min=260.0, min_cool_margin_k=0.12,
                mid_cool_margin_k=0.18,
            ))
        # Test lower/higher light-load water targets with inherited pressure matching.
        # The inherited >1.5 K emergency still commands 350 K, independently
        # of this factor. No post-action editing or estimator mismatch.
        config = None
        if self.candidate in ("h", "w"):
            config = PolicyConfig(hws_min_frac=0.55 if self.candidate == "h" else 0.95)
        super().__init__(building_meta_data, action_spec, config=config, economic_planner=planner)

    def reset(self) -> None:
        super().reset()
        self.solo_coast_checks = 0
        self.solo_forecast_ready = 0
        self.solo_threshold_changes = 0

    def _coasting_thresholds(
        self, ahu_index: int, temperatures: np.ndarray, lower: np.ndarray,
        upper: np.ndarray, oat: float | None, heat_margin: float,
        defaults: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        if not self.solo_coast_enabled:
            return defaults
        self.solo_coast_checks += 1
        bank = self._thermal_bank
        if bank is None or not temperatures.size:
            return defaults
        ready = np.asarray(getattr(bank, "_prediction_ready", []), dtype=bool)
        valid = np.asarray(getattr(bank, "_latest_valid", []), dtype=bool)
        if ready.shape != (self.n_ahu, 2) or valid.shape != (self.n_ahu,):
            return defaults
        if not ready[ahu_index].any() or not valid[ahu_index]:
            return defaults
        if oat is None or not np.isfinite(oat):
            return defaults
        # A ready gain is required for the direction exposed to outdoor load.
        direction = 0 if oat < float(np.mean(temperatures)) else 1
        if not ready[ahu_index, direction]:
            return defaults
        theta = np.asarray(bank.theta_physical, dtype=np.float64)
        if theta.shape != (self.n_ahu, 4):
            return defaults
        bias, exchange = theta[ahu_index, :2]
        if not np.isfinite([bias, exchange, heat_margin]).all() or not 0 <= exchange <= 0.25:
            return defaults
        if not (np.isfinite(temperatures).all() and np.isfinite(lower).all()
                and np.isfinite(upper).all() and np.all(lower < upper)):
            return defaults
        forecast = temperatures.copy()
        heat_drift = cool_drift = 0.0
        for _ in range(2):
            forecast += bias + exchange * (oat - forecast)
            heat_drift = max(heat_drift, float(np.max(temperatures - forecast)))
            cool_drift = max(cool_drift, float(np.max(forecast - temperatures)))
        self.solo_forecast_ready += 1
        ce, _, cw, _ = defaults
        # Keep the minimum-on/off, low-flow and no-current-error gates in v3.2.
        # Reserve the full 10-minute passive drift even on the wake decision.
        he = min(0.45, max(0.20, heat_margin))
        hw = min(0.25, 0.70 * he)
        result = (ce + cool_drift + 0.03, he + heat_drift + 0.03,
                  cw + cool_drift + 0.03, hw + heat_drift + 0.03)
        self.solo_threshold_changes += int(result != defaults)
        return result

def make_policy(metadata: dict[str, Any], action_spec: Any, candidate: str) -> TransferPolicy:
    """Shared factory for local evaluation and the offline submission artifact."""
    if candidate == "s0":
        return TransferPolicy(metadata, action_spec)
    return SoloPolicy(metadata, action_spec, candidate=candidate)
