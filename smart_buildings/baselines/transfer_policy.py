"""Upgraded v1 HVAC control policy built on PIDWaterResetPolicy."""

from typing import Any

import numpy as np 

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class TransferPolicy(PIDWaterResetPolicy):
    """Physics-aware PIDWaterResetPolicy with asymmetric pre-cooling and heating fan shaping."""

    PRE_COOL_HOURS = 4
    COLD_OAT_K = 280.0
    HEAT_FAN_EXP = 1.5

    def __init__(
        self,
        building_meta_data,
        action_spec,
        kp: float = 0.5,
        ki: float = 0.02,
        kd: float = 0.1,
        zone_damper_full_k: float = 2.0,
    ) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            kp=kp,
            ki=ki,
            kd=kd,
            zone_damper_full_k=zone_damper_full_k,
        )
        names = list(self.field_names)
        self.idx_soon = names.index("comfort_mode_soon") if "comfort_mode_soon" in names else None
        self.all_reheat_indices = [
            idx["reheat_valve_percentage_command"]
            for idx in self.zone_action_indices.values()
            if "reheat_valve_percentage_command" in idx
        ]

    @property
    def name(self) -> str:
        return "transfer"

    def _pre_cool_active(self, obs: np.ndarray) -> bool:
        if self.idx_soon is not None and obs[self.idx_soon] > 0.5:
            return True
        hour, day = self._get_hour_and_day(obs)
        for k in range(1, self.PRE_COOL_HOURS + 1):
            d, h = divmod((day * 24 + hour + k) % 168, 24)
            if d < 5 and self.morning_start_hour <= h < self.evening_start_hour:
                return True
        return False

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        orig_comfort, orig_eco = self.comfort_temp_window, self.eco_temp_window
        try:
            # Cap only cooling setback ahead of occupancy (~4h slab lag) without wasting night heat.
            if self._pre_cool_active(obs):
                self.eco_temp_window = (orig_eco[0], orig_comfort[1])
            action = super().get_action(obs)
        finally:
            self.comfort_temp_window, self.eco_temp_window = orig_comfort, orig_eco

        cont = action["continuous_action"]
        disc = action["discrete_action"]

        for ctrl in self.ahu_controllers:
            pi = ctrl["pressure_idx"]
            if pi is None or cont[pi] <= -1.0:
                continue
            u = float(cont[ctrl["temp_idx"]])
            oat_idx = ctrl.get("oat_idx")
            if u > 0.0 and oat_idx is not None:
                oat = float(obs[oat_idx])
                # Soften static pressure against freezing outside air; preserve full flow for cooling/mild recovery.
                if np.isfinite(oat) and oat < self.COLD_OAT_K:
                    cont[pi] = np.float32(np.clip(2.0 * (u ** self.HEAT_FAN_EXP) - 1.0, -1.0, 1.0))

        # Disable HWS pump and boiler when no zone opens its reheat valve.
        max_reheat = max((float(cont[i]) for i in self.all_reheat_indices), default=-1.0)
        if max_reheat <= -0.99:
            if self.water_temp_idx is not None:
                cont[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = -1.0
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = 0

        return action
