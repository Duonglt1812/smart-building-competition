"""Standalone v2 HVAC control policy built on PolicyConfig and Block 1 Supervisory control."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from smart_buildings.baselines.g36_components import (
    PolicyConfig,
    SupervisoryMode,
    SupervisoryStateMachine,
)
from smart_buildings.smart_control.simulator import building_utils

# Native ranges matching bounded action normalizers in generated scenario configs.
SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
STATIC_PRESSURE_MAX_PA = 2000.0
MIN_STATIC_PRESSURE_PA = 200.0
HWS_MAX_DP_BAR = 20.0
T_SUP_COLD_SAT_MARGIN_K = 3.0
MIN_DAMPER_FLOOR = 0.10
ZONE_FLOW_AREA_DIVISOR = 50.0
VAV_MAX_AIRFLOW_M3S = 2.0
VAV_MAX_DISCHARGE_K = 308.15
HEAT_PRESSURE_CAP_NORM = -0.50
PRECOND_MAX_STEPS = 12
MIN_ON_STEPS = 2
MIN_OFF_STEPS = 2
MIN_FROST_OFF_STEPS = 4
FROST_HYSTERESIS_K = 0.05
FROST_EMERGENCY_DROP_K = 3.0
COAST_ENTER_MARGIN_K = 0.45
COAST_WAKE_MARGIN_K = 0.25
OFF_CYCLE_ENTER_MULT = 0.85
HEAT_FLOW_KP = 0.45
HEAT_FLOW_KI = 0.018
WATER_COIL_CW_PER_SQRT_BAR = 125.58
AIR_CA_AT_200PA_FULL_D = 763.5
# Breakeven K of outside-air cooling advantage per Pa of fan static pressure:
# COP / (fan_eff * rho * cp) = 3.5 / (0.9 * 1.2 * 1006) = 0.00322 K/Pa.
ECON_K_PER_PA = 0.00322
CV_AREA_M2 = 0.04  # 20 cm x 20 cm control volume default
COLD_SETBACK_OAT_HIGH_K = 275.0
COLD_SETBACK_OAT_SPAN_K = 15.0  # Ramps from 275 K down to 260 K


class TransferPolicy:
    """Decoupled per-zone HVAC controller with Supervisory State Machine and 200 Pa T&R."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        config: PolicyConfig | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.cfg = config or PolicyConfig()

        self.comfort_temp_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_temp_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = list(building_meta_data["observation_field_names"])
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        norm_meta = building_meta_data["observation_normalization_metadata"]
        z_norm = norm_meta["zone_air_temperature_sensor"]
        self.zone_temp_mean = float(z_norm["sample_mean"])
        self.zone_temp_std = float(z_norm["sample_std"])

        field_index = {name: i for i, name in enumerate(self.field_names)}
        self.idx_comfort_now = field_index.get("comfort_mode_now")
        self.idx_comfort_soon = field_index.get("comfort_mode_soon")
        self.idx_num_occupants = field_index.get("num_occupants")
        self.hod_sin_index = field_index.get("hod_sin_000")
        self.hod_cos_index = field_index.get("hod_cos_000")
        self.dow_sin_index = field_index.get("dow_sin_000")
        self.dow_cos_index = field_index.get("dow_cos_000")

        self.room_areas_m2: dict[str, float] = {}
        self.room_area_scales = self._compute_room_area_scales()
        self._build_ahu_mapping(field_index)

        self.supervisor = SupervisoryStateMachine(
            self.cfg,
            morning_start_hour=self.morning_start_hour,
            evening_start_hour=self.evening_start_hour,
        )
        self.reset()

    def _compute_room_area_scales(self) -> dict[str, float]:
        """Compute normalized floor-area scale [0.15, 1.0] per room from zone_map."""
        floor_plan = self.metadata.get("floor_plan")
        if floor_plan is None:
            return {}
        zone_map = self.metadata.get("zone_map")
        effective_zone_map = zone_map if zone_map is not None else floor_plan
        try:
            room_dict, *_ = building_utils.construct_building_data_types(
                floor_plan=np.asarray(floor_plan),
                zone_map=np.asarray(effective_zone_map),
            )
        except Exception:
            return {}

        scales: dict[str, float] = {}
        for room_id, coords in room_dict.items():
            area_m2 = len(coords) * CV_AREA_M2
            self.room_areas_m2[room_id] = float(area_m2)
            scales[room_id] = float(np.clip(area_m2 / 100.0, 0.15, 1.0))
        return scales

    def _build_ahu_mapping(self, field_index: dict[str, int]) -> None:
        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.n_ahu]

        self.ahu_controllers: list[dict[str, Any]] = []
        self.all_reheat_indices: list[int] = []

        for i, ahu_id in enumerate(ahu_ids):
            rooms = self.ahu_zone_assignments[ahu_id]
            zones: list[dict[str, Any]] = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                temp_obs_idx = field_index.get(f"{vav_id}_zone_air_temperature_sensor")
                if temp_obs_idx is None:
                    continue
                act_map = self.zone_action_indices.get(vav_id, {})
                damper_idx = act_map.get("supply_air_damper_percentage_command")
                reheat_idx = act_map.get("reheat_valve_percentage_command")
                if reheat_idx is not None:
                    self.all_reheat_indices.append(reheat_idx)
                area_scale = self.room_area_scales.get(room, 1.0)
                zones.append(
                    {
                        "room_id": room,
                        "vav_id": vav_id,
                        "temp_obs_idx": temp_obs_idx,
                        "heat_sp_idx": field_index.get(
                            f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"
                        ),
                        "cool_sp_idx": field_index.get(
                            f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"
                        ),
                        "damper_idx": damper_idx,
                        "reheat_idx": reheat_idx,
                        "area_scale": area_scale,
                        "area_m2": self.room_areas_m2.get(room, 100.0),
                        "damper_full_k": self.cfg.damper_full_k,
                        "reheat_full_k": self.cfg.reheat_full_k,
                    }
                )

            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": self.pressure_indices[i] if i < len(self.pressure_indices) else None,
                    "recirc_idx": (
                        self.recirculation_indices[i] if i < len(self.recirculation_indices) else None
                    ),
                    "run_discrete_idx": i,
                    "oat_idx": field_index.get(f"ahs_{ahu_id}_outside_air_temperature_sensor"),
                    "zones": zones,
                }
            )

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        )
        self.water_discrete_idx = self.n_discrete - 1

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        match = re.search(r"(\d+)", name)
        return int(match.group(1)) if match else 0

    @property
    def name(self) -> str:
        return "transfer"

    def reset(self) -> None:
        self.ahu_pressure_norm = [-1.0] * self.n_ahu
        self.ahu_cool_integral = [0.0] * self.n_ahu
        self.ahu_t_sup: list[float | None] = [None] * self.n_ahu
        self.ahu_is_on: list[bool] = [False] * self.n_ahu
        self.ahu_state_steps: list[int] = [100] * self.n_ahu
        self.ahu_frost_active: list[bool] = [False] * self.n_ahu
        self.ahu_coasting: list[bool] = [False] * self.n_ahu
        self.zone_cool_int: dict[str, float] = {}
        self.zone_heat_int: dict[str, float] = {}
        self.precond_steps: int = 0
        self.supervisor.reset()

    def _set_ahu_run(
        self, i: int, on: bool, discrete: np.ndarray, ctrl: dict[str, Any]
    ) -> None:
        if self.ahu_is_on[i] == on:
            self.ahu_state_steps[i] += 1
        else:
            self.ahu_is_on[i] = on
            self.ahu_state_steps[i] = 1
        if 0 <= ctrl["run_discrete_idx"] < self.n_discrete:
            discrete[ctrl["run_discrete_idx"]] = 1 if on else 0

    def _shut_ahu_off(
        self,
        i: int,
        discrete: np.ndarray,
        ctrl: dict[str, Any],
        clear_cool_int: bool = False,
    ) -> None:
        """Trim AHU pressure, decay cooling integral, clear T_sup memory, and command AHU OFF."""
        self.ahu_pressure_norm[i] = max(-1.0, self.ahu_pressure_norm[i] - self.cfg.p_step_down)
        self.ahu_cool_integral[i] = 0.0 if clear_cool_int else self.ahu_cool_integral[i] * 0.90
        self.ahu_t_sup[i] = None
        self._set_ahu_run(i, False, discrete, ctrl)

    def _hold_ahu_min_on_idle(
        self,
        i: int,
        continuous: np.ndarray,
        discrete: np.ndarray,
        ctrl: dict[str, Any],
    ) -> None:
        """Hold fan ON at 200 Pa floor with chiller/reheat off to complete MIN_ON_STEPS."""
        p_norm = max(-1.0, self.ahu_pressure_norm[i] - self.cfg.p_step_down)
        self.ahu_pressure_norm[i] = p_norm
        self.ahu_cool_integral[i] *= 0.90
        self.ahu_t_sup[i] = None
        continuous[ctrl["temp_idx"]] = 1.0
        if ctrl["pressure_idx"] is not None:
            continuous[ctrl["pressure_idx"]] = p_norm
        if ctrl["recirc_idx"] is not None:
            continuous[ctrl["recirc_idx"]] = 1.0
        self._set_ahu_run(i, True, discrete, ctrl)

    @staticmethod
    def _t_sup_to_norm(t_sup: float) -> float:
        return float(
            np.clip(
                2.0 * (t_sup - SUPPLY_AIR_MIN_K) / (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K) - 1.0,
                -1.0,
                1.0,
            )
        )

    def _denormalize_zone_temp(self, norm_val: float) -> float:
        return float(norm_val) * self.zone_temp_std + self.zone_temp_mean

    @staticmethod
    def _cyclic_to_index(sin_val: float, cos_val: float, period: int) -> int:
        angle = float(np.arctan2(sin_val, cos_val))
        if angle < 0.0:
            angle += 2.0 * np.pi
        return int(np.floor(period * angle / (2.0 * np.pi)))

    def _read_schedule_signals(
        self, obs: np.ndarray
    ) -> tuple[bool, bool, float | None, int | None]:
        """Prefer timezone-local comfort_mode flags; fall back to hod/dow when absent."""
        hour: int | None = None
        day: int | None = None
        if self.hod_sin_index is not None and self.hod_cos_index is not None:
            hour = self._cyclic_to_index(obs[self.hod_sin_index], obs[self.hod_cos_index], 24)
        if self.dow_sin_index is not None and self.dow_cos_index is not None:
            day = self._cyclic_to_index(obs[self.dow_sin_index], obs[self.dow_cos_index], 7)

        if self.idx_comfort_now is not None:
            comfort_now = bool(obs[self.idx_comfort_now] > 0.5)
        elif hour is not None and day is not None:
            comfort_now = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        else:
            comfort_now = False

        if self.idx_comfort_soon is not None:
            comfort_soon = bool(obs[self.idx_comfort_soon] > 0.5)
        elif hour is not None and day is not None:
            d_next, h_next = divmod((day * 24 + hour + 1) % 168, 24)
            comfort_soon = d_next < 5 and self.morning_start_hour <= h_next < self.evening_start_hour
        else:
            comfort_soon = False

        num_occ = float(obs[self.idx_num_occupants]) if self.idx_num_occupants is not None else None
        return comfort_now, comfort_soon, num_occ, hour

    def _read_zone_sensor_band(self, obs: np.ndarray, zone: dict[str, Any]) -> tuple[float, float]:
        """Read per-zone raw Kelvin setpoint sensors with comfort_temp_window fallback."""
        lo_default, hi_default = self.comfort_temp_window
        lo_idx, hi_idx = zone["heat_sp_idx"], zone["cool_sp_idx"]
        lo = float(obs[lo_idx]) if lo_idx is not None else lo_default
        hi = float(obs[hi_idx]) if hi_idx is not None else hi_default
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return lo_default, hi_default
        return lo, hi

    def _read_ahu_oat(self, obs: np.ndarray, ctrl: dict[str, Any]) -> float | None:
        oat_idx = ctrl.get("oat_idx")
        if oat_idx is None:
            return None
        oat = float(obs[oat_idx])
        return oat if np.isfinite(oat) else None

    def _resolve_zone_oat(
        self, obs: np.ndarray, zone: dict[str, Any], oat: float | None
    ) -> float | None:
        if oat is not None:
            return oat
        for ctrl in self.ahu_controllers:
            if zone in ctrl["zones"]:
                return self._read_ahu_oat(obs, ctrl)
        return None

    def _effective_zone_band(
        self,
        obs: np.ndarray,
        zone: dict[str, Any],
        mode: SupervisoryMode,
        oat: float | None = None,
    ) -> tuple[float, float]:
        if mode in (SupervisoryMode.UNOCCUPIED_OFF, SupervisoryMode.HOLIDAY_RELEASE):
            frost_floor = self.cfg.eco_frost_temp_k
            oat = self._resolve_zone_oat(obs, zone, oat)
            if oat is not None and np.isfinite(oat) and oat < COLD_SETBACK_OAT_HIGH_K:
                cold_alpha = float(
                    np.clip((COLD_SETBACK_OAT_HIGH_K - oat) / COLD_SETBACK_OAT_SPAN_K, 0.0, 1.0)
                )
                target_floor = max(
                    frost_floor,
                    self.comfort_temp_window[0] - self.cfg.cold_setback_max_drop_k,
                )
                frost_floor = frost_floor + cold_alpha * (target_floor - frost_floor)
            return frost_floor, 330.0

        if mode == SupervisoryMode.PRE_CONDITIONING:
            if self.precond_steps < 6:
                return self.cfg.eco_frost_temp_k, 330.0
            progress = min(1.0, (self.precond_steps - 5) / float(PRECOND_MAX_STEPS - 5))
            c_lo, c_hi = self.comfort_temp_window
            return c_lo - 6.0 * (1.0 - progress), c_hi + 2.5 * (1.0 - progress)

        s_lo, s_hi = self._read_zone_sensor_band(obs, zone)
        # Guard against 1-step-stale night eco setpoint sensors at 06:00 workday start.
        if self.supervisor.prev_comfort_now:
            c_lo, c_hi = self.comfort_temp_window
            s_lo = max(s_lo, c_lo)
            s_hi = min(s_hi, c_hi)
            if s_lo >= s_hi:
                s_lo, s_hi = c_lo, c_hi

        if mode == SupervisoryMode.PRE_DEPARTURE_COAST:
            return s_lo, s_hi

        if mode == SupervisoryMode.LUNCH_VACANCY:
            return s_lo - self.cfg.lunch_relax_k, s_hi + self.cfg.lunch_relax_k

        # OCCUPIED: tighten inner margins; small rooms get extra buffer via small_zone_boost.
        zone_boost = self.cfg.small_zone_boost * (1.0 - zone.get("area_scale", 1.0))
        lo_eff = s_lo + self.cfg.margin_heat_k + zone_boost
        hi_eff = s_hi - self.cfg.margin_cool_k - zone_boost
        if lo_eff >= hi_eff:
            mid = 0.5 * (s_lo + s_hi)
            return mid - 0.05, mid + 0.05
        return lo_eff, hi_eff

    def _economizer_recirculation(
        self,
        obs: np.ndarray,
        ctrl: dict[str, Any],
        inside_temps: list[float],
        u: float,
        p_norm: float,
        band_lo: float,
    ) -> float:
        oat_idx = ctrl["oat_idx"]
        if oat_idx is None or not inside_temps:
            return 1.0
        oat = float(obs[oat_idx])
        inside = float(np.mean(inside_temps))
        if not np.isfinite(oat) or oat >= inside:
            return 1.0

        pressure_pa = max((p_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA, MIN_STATIC_PRESSURE_PA)
        if (inside - oat) <= pressure_pa * ECON_K_PER_PA:
            return 1.0

        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K)
        target = max(target, band_lo)
        if inside <= target:
            return 1.0

        outside_frac = (inside - target) / (inside - oat)
        recirc = float(np.clip(1.0 - outside_frac, 0.0, 1.0))
        return 2.0 * recirc - 1.0

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        comfort_now, comfort_soon, num_occ, hour = self._read_schedule_signals(obs)
        mode = self.supervisor.update(comfort_now, comfort_soon, num_occ, hour=hour)
        if mode == SupervisoryMode.PRE_CONDITIONING:
            self.precond_steps = min(PRECOND_MAX_STEPS, self.precond_steps + 1)
        else:
            self.precond_steps = 0

        # Safe default: dampers/reheat/pressures/water_temp at floor (-1), recirc max (1), run cmds off (0).
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        active_hold_mode = mode in (SupervisoryMode.OCCUPIED, SupervisoryMode.LUNCH_VACANCY)
        active_precond = mode == SupervisoryMode.PRE_CONDITIONING and self.precond_steps >= 6
        unocc_frost_mode = (
            mode in (SupervisoryMode.UNOCCUPIED_OFF, SupervisoryMode.HOLIDAY_RELEASE)
            or (mode == SupervisoryMode.PRE_CONDITIONING and self.precond_steps < 6)
        )
        all_heat_shortfalls: list[float] = []
        max_heat_global = 0.0
        max_reheat_flow_ratio = 0.0
        min_heating_oat: float | None = None

        for i, ctrl in enumerate(self.ahu_controllers):
            zones = ctrl["zones"]
            if not zones:
                continue

            oat = self._read_ahu_oat(obs, ctrl)
            z_temps: list[tuple[dict[str, Any], float]] = []
            for z in zones:
                t_z = self._denormalize_zone_temp(obs[z["temp_obs_idx"]])
                if np.isfinite(t_z):
                    z_temps.append((z, t_z))
            if not z_temps:
                self.ahu_coasting[i] = False
                self._set_ahu_run(i, False, discrete, ctrl)
                continue

            if not active_hold_mode:
                self.ahu_coasting[i] = False

            if unocc_frost_mode:
                frost_floor = self._effective_zone_band(
                    obs, z_temps[0][0], SupervisoryMode.UNOCCUPIED_OFF, oat=oat
                )[0]
                z_min_ahu = min(t_z for _, t_z in z_temps)
                if self.ahu_frost_active[i]:
                    if (
                        self.ahu_state_steps[i] >= MIN_ON_STEPS
                        and z_min_ahu >= frost_floor + FROST_HYSTERESIS_K
                    ):
                        self.ahu_frost_active[i] = False
                else:
                    if z_min_ahu < frost_floor - FROST_EMERGENCY_DROP_K or (
                        z_min_ahu < frost_floor and self.ahu_state_steps[i] >= MIN_FROST_OFF_STEPS
                    ):
                        self.ahu_frost_active[i] = True
                if not self.ahu_frost_active[i]:
                    for z, _ in z_temps:
                        vid = z["vav_id"]
                        self.zone_cool_int[vid] = 0.0
                        self.zone_heat_int[vid] = 0.0
                    self._shut_ahu_off(i, discrete, ctrl, clear_cool_int=True)
                    continue
                frost_lo_eff = frost_floor + FROST_HYSTERESIS_K
            else:
                self.ahu_frost_active[i] = False
                frost_lo_eff = self.cfg.eco_frost_temp_k

            cur_p_pa = max(
                (self.ahu_pressure_norm[i] + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA,
                MIN_STATIC_PRESSURE_PA,
            )
            fl_max_cur = VAV_MAX_AIRFLOW_M3S * float(np.sqrt(cur_p_pa / STATIC_PRESSURE_MAX_PA))
            fl_max_200 = VAV_MAX_AIRFLOW_M3S * float(
                np.sqrt(MIN_STATIC_PRESSURE_PA / STATIC_PRESSURE_MAX_PA)
            )

            # (zone, t_z, cool_err, heat_err, fc_active, fh_active, s_lo, s_hi)
            zone_evals: list[tuple[dict[str, Any], float, float, float, float, float, float, float]] = []
            inside_temps: list[float] = []
            any_cool_active = False
            any_heat_active = False
            max_cool = 0.0
            max_heat = 0.0
            max_fc_active = 0.0
            base_total_flow = 0.0
            max_cool_key = -1.0
            max_signed_cool_diff = -10.0
            min_cool_headroom = 10.0
            min_heat_headroom = 10.0
            hi_band_ref = self.comfort_temp_window[1]
            lo_band_ref = self.comfort_temp_window[0]

            for z, t_z in z_temps:
                if unocc_frost_mode:
                    lo_eff, hi_eff = frost_lo_eff, 330.0
                else:
                    lo_eff, hi_eff = self._effective_zone_band(obs, z, mode, oat=oat)

                if active_hold_mode:
                    s_lo, s_hi = self._read_zone_sensor_band(obs, z)
                    if self.supervisor.prev_comfort_now:
                        c_lo, c_hi = self.comfort_temp_window
                        s_lo = max(s_lo, c_lo)
                        s_hi = min(s_hi, c_hi)
                        if s_lo >= s_hi:
                            s_lo, s_hi = c_lo, c_hi
                    if mode == SupervisoryMode.LUNCH_VACANCY:
                        s_lo -= self.cfg.lunch_relax_k
                        s_hi += self.cfg.lunch_relax_k
                    min_heat_headroom = min(min_heat_headroom, t_z - s_lo)
                    min_cool_headroom = min(min_cool_headroom, s_hi - t_z)
                else:
                    s_lo, s_hi = lo_eff, hi_eff

                cool_err = max(0.0, t_z - hi_eff)
                heat_err = max(0.0, lo_eff - t_z)
                max_signed_cool_diff = max(max_signed_cool_diff, t_z - hi_eff)

                vav_id = z["vav_id"]
                fc = self.zone_cool_int.get(vav_id, 0.0)
                fh = self.zone_heat_int.get(vav_id, 0.0)
                if unocc_frost_mode:
                    fc = 0.0
                    fh = 0.0
                elif active_hold_mode and self.ahu_coasting[i]:
                    # Gently bleed integrals while coasting OFF so restart has zero windup.
                    fc *= 0.96
                    fh *= 0.96
                elif mode == SupervisoryMode.PRE_DEPARTURE_COAST:
                    # Gentle decay instead of wiping prevents hour-18 comfort spikes.
                    fc *= 0.75
                    fh *= 0.75
                else:
                    if heat_err > 0.0:
                        fc = 0.0
                    elif cool_err > 0.0:
                        fc = min(fl_max_cur, fc + 0.025 * cool_err)
                    elif active_hold_mode and t_z < hi_eff - 0.35:
                        fc = max(0.0, fc - 0.05 * ((hi_eff - 0.35) - t_z))
                    elif not active_hold_mode:
                        fc *= 0.5

                    if cool_err > 0.0:
                        fh = 0.0
                    elif heat_err > 0.0:
                        fh = min(fl_max_cur * self.cfg.max_heat_damper, fh + HEAT_FLOW_KI * heat_err)
                    elif active_hold_mode and t_z > lo_eff:
                        fh = max(0.0, fh - 0.12 * (t_z - lo_eff))
                        if t_z > lo_eff + 0.8:
                            fh *= 0.5
                    elif not active_hold_mode:
                        fh *= 0.5

                self.zone_cool_int[vav_id] = fc
                self.zone_heat_int[vav_id] = fh

                is_coast = mode == SupervisoryMode.PRE_DEPARTURE_COAST
                fc_active = fc if ((active_hold_mode and t_z > lo_eff + 0.8) or is_coast) else 0.0
                fh_active = (
                    fh if (((active_hold_mode or active_precond) and t_z < hi_eff - 0.8) or is_coast) else 0.0
                )
                if cool_err > 0.0 or fc_active > 0.015:
                    any_cool_active = True
                    base_total_flow += (
                        (z["area_m2"] / ZONE_FLOW_AREA_DIVISOR) * (0.65 * cool_err / max(t_z - 288.0, 2.5))
                        + fc_active
                    )
                if heat_err > 0.0 or fh_active > 0.015:
                    any_heat_active = True
                    base_total_flow += (
                        (z["area_m2"] / ZONE_FLOW_AREA_DIVISOR)
                        * (HEAT_FLOW_KP * heat_err / max(VAV_MAX_DISCHARGE_K - t_z, 4.0))
                        + fh_active
                    )

                zone_evals.append((z, t_z, cool_err, heat_err, fc_active, fh_active, s_lo, s_hi))
                inside_temps.append(t_z)
                all_heat_shortfalls.append(heat_err)
                max_cool = max(max_cool, cool_err)
                max_heat = max(max_heat, heat_err)
                max_fc_active = max(max_fc_active, fc_active)
                cool_key = cool_err + 0.5 * fc_active
                if cool_key > max_cool_key and (cool_err > 0.0 or fc_active > 0.015):
                    max_cool_key = cool_key
                    hi_band_ref = hi_eff
                    lo_band_ref = lo_eff

            min_ahu_flow_200 = len(zone_evals) * MIN_DAMPER_FLOOR * fl_max_200

            if active_hold_mode:
                if self.ahu_coasting[i]:
                    stay_off = (
                        min_cool_headroom > COAST_WAKE_MARGIN_K
                        and min_heat_headroom > COAST_WAKE_MARGIN_K
                    ) or (
                        self.ahu_state_steps[i] < MIN_OFF_STEPS
                        and min_cool_headroom > 0.0
                        and min_heat_headroom > 0.0
                    )
                    if stay_off:
                        self._shut_ahu_off(i, discrete, ctrl)
                        continue
                    self.ahu_coasting[i] = False
                else:
                    if (
                        self.ahu_is_on[i]
                        and self.ahu_state_steps[i] >= MIN_ON_STEPS
                        and cur_p_pa <= 250.0
                        and max_cool == 0.0
                        and max_heat == 0.0
                        and min_cool_headroom >= COAST_ENTER_MARGIN_K
                        and min_heat_headroom >= COAST_ENTER_MARGIN_K
                        and (
                            (not any_cool_active and not any_heat_active)
                            or base_total_flow < OFF_CYCLE_ENTER_MULT * min_ahu_flow_200
                        )
                    ):
                        self.ahu_coasting[i] = True
                        self._shut_ahu_off(i, discrete, ctrl)
                        continue

                    if not any_cool_active and not any_heat_active:
                        if self.ahu_is_on[i] and self.ahu_state_steps[i] < MIN_ON_STEPS:
                            self._hold_ahu_min_on_idle(i, continuous, discrete, ctrl)
                        else:
                            self.ahu_coasting[i] = True
                            self._shut_ahu_off(i, discrete, ctrl)
                        continue
            elif not any_cool_active and not any_heat_active:
                if unocc_frost_mode and self.ahu_is_on[i] and self.ahu_state_steps[i] < MIN_ON_STEPS:
                    self._hold_ahu_min_on_idle(i, continuous, discrete, ctrl)
                else:
                    self._shut_ahu_off(i, discrete, ctrl, clear_cool_int=unocc_frost_mode)
                continue

            hot_oat = (oat is not None) and (oat > self.comfort_temp_window[1])
            ignore_mild_hot_heat = hot_oat and max_heat < self.cfg.hws_hyst_k
            cool_dominates = any_cool_active and (
                (not any_heat_active)
                or ignore_mild_hot_heat
                or (max_cool > 0.0 and max_cool >= 0.8 * max_heat)
            )

            if cool_dominates:
                self._set_ahu_run(i, True, discrete, ctrl)

                # Smooth PI + anti-windup + non-economizer cold-T_sup priority for hot climates.
                t_sup_hi = hi_band_ref - 0.8
                max_drop = max(0.0, t_sup_hi - SUPPLY_AIR_MIN_K)
                hot_oat_cool = (oat is not None) and (oat > hi_band_ref)
                pi_err = max_cool
                if hot_oat_cool and max_signed_cool_diff >= -0.35:
                    pi_err = max(max_cool, 0.35 * min(1.0, max_fc_active / 0.25))

                p_drop = self.cfg.cool_gain * max_cool
                if max_signed_cool_diff < -0.35 and max_cool == 0.0:
                    self.ahu_cool_integral[i] = max(0.0, self.ahu_cool_integral[i] - 0.15)
                elif pi_err > 0.0:
                    if p_drop + self.ahu_cool_integral[i] < max_drop:
                        self.ahu_cool_integral[i] = min(
                            max_drop, self.ahu_cool_integral[i] + self.cfg.ki_ahu * pi_err
                        )
                    else:
                        self.ahu_cool_integral[i] = min(self.ahu_cool_integral[i], max_drop)

                t_sup_target = float(
                    np.clip(t_sup_hi - p_drop - self.ahu_cool_integral[i], SUPPLY_AIR_MIN_K, t_sup_hi)
                )
                if self.ahu_t_sup[i] is not None:
                    alpha = float(np.clip(self.cfg.kp_ahu, 0.1, 1.0))
                    t_sup = self.ahu_t_sup[i] + alpha * (t_sup_target - self.ahu_t_sup[i])
                else:
                    t_sup = t_sup_target
                t_sup = float(np.clip(t_sup, SUPPLY_AIR_MIN_K, t_sup_hi))
                self.ahu_t_sup[i] = t_sup
                u = self._t_sup_to_norm(t_sup)

                cool_damper_positions: list[tuple[float, float]] = []
                mixed_reheat_errs: list[float] = []
                for z, t_z, cool_err, heat_err, fc_act, fh_act, _, _ in zone_evals:
                    if cool_err > 0.0 or fc_act > 0.015:
                        dt_air = max(t_z - t_sup, 2.5)
                        flow_p = (z["area_m2"] / ZONE_FLOW_AREA_DIVISOR) * (0.65 * cool_err / dt_air)
                        flow_req = flow_p + fc_act
                        damper = float(np.clip(flow_req / fl_max_cur, 0.0, 1.0))
                        reheat = 0.0
                        cool_damper_positions.append((damper, cool_err))
                    elif heat_err > 0.0 or fh_act > 0.015:
                        damper = 0.0
                        if (
                            oat is not None
                            and oat > self.comfort_temp_window[1]
                            and heat_err < self.cfg.hws_hyst_k
                        ):
                            reheat = 0.0
                        else:
                            reheat = float(
                                np.clip(
                                    max(
                                        heat_err / z["reheat_full_k"],
                                        fh_act / max(1e-6, MIN_DAMPER_FLOOR * fl_max_cur),
                                    ),
                                    0.0,
                                    1.0,
                                )
                            )
                            if z["reheat_idx"] is not None and (2.0 * reheat - 1.0) > -0.99:
                                mixed_reheat_errs.append(heat_err)
                    else:
                        damper = 0.0
                        reheat = 0.0
                    if z["damper_idx"] is not None:
                        continuous[z["damper_idx"]] = 2.0 * damper - 1.0
                    if z["reheat_idx"] is not None:
                        continuous[z["reheat_idx"]] = 2.0 * reheat - 1.0

                # 200 Pa T&R Cascade: drive T_sup cold before escalating static pressure.
                inside_mean = float(np.mean(inside_temps)) if inside_temps else hi_band_ref
                econ_active = (oat is not None) and ((inside_mean - oat) > cur_p_pa * ECON_K_PER_PA)
                t_sup_cold_sat = t_sup <= (SUPPLY_AIR_MIN_K + T_SUP_COLD_SAT_MARGIN_K)
                damper_starving = any(
                    d >= self.cfg.damper_starve_thresh and err > 0.4 for d, err in cool_damper_positions
                )
                extreme_overheat = max_cool > 2.5 and t_sup <= (SUPPLY_AIR_MIN_K + 4.0)
                escalate_p = (t_sup_cold_sat or econ_active) and (damper_starving or extreme_overheat)
                if max_heat > 0.0 and max_cool <= 2.0:
                    escalate_p = False

                p_norm = self.ahu_pressure_norm[i]
                if escalate_p:
                    p_norm = min(1.0, p_norm + self.cfg.p_step_up)
                else:
                    p_norm = max(-1.0, p_norm - self.cfg.p_step_down)
                self.ahu_pressure_norm[i] = p_norm

                if mixed_reheat_errs:
                    new_p_pa = max(
                        (p_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA,
                        MIN_STATIC_PRESSURE_PA,
                    )
                    max_reheat_flow_ratio = max(
                        max_reheat_flow_ratio,
                        MIN_DAMPER_FLOOR * float(np.sqrt(new_p_pa / MIN_STATIC_PRESSURE_PA)),
                    )
                    max_heat_global = max(max_heat_global, max(mixed_reheat_errs))
                    if oat is not None:
                        min_heating_oat = oat if min_heating_oat is None else min(min_heating_oat, oat)

                continuous[ctrl["temp_idx"]] = u
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = p_norm
                if ctrl["recirc_idx"] is not None:
                    continuous[ctrl["recirc_idx"]] = self._economizer_recirculation(
                        obs, ctrl, inside_temps, u, p_norm, lo_band_ref
                    )
            else:
                self.ahu_cool_integral[i] = 0.0
                self.ahu_t_sup[i] = None
                if ignore_mild_hot_heat:
                    # Mild cold dip in hot ambient: let envelope heat gain warm the zone without boiler/OA blast.
                    if active_hold_mode and self.ahu_is_on[i] and self.ahu_state_steps[i] < MIN_ON_STEPS:
                        self._hold_ahu_min_on_idle(i, continuous, discrete, ctrl)
                    else:
                        if active_hold_mode:
                            self.ahu_coasting[i] = True
                        self._shut_ahu_off(i, discrete, ctrl)
                    continue

                t_mixed_est = (
                    (0.7 * float(np.mean(inside_temps)) + 0.3 * float(oat))
                    if (oat is not None and inside_temps)
                    else None
                )

                # Dual-Max 3-Tier Heating:
                # Tier 1: modulate reheat at 0.10 min damper & 200 Pa
                # Tier 2: lock reheat = 1.0 (308.15 K ceiling) & expand cold-zone damper at 200 Pa
                heating_cmds: list[tuple[dict[str, Any], float, float, float]] = []
                max_ahu_reheat_norm = -1.0
                heat_damper_positions: list[tuple[float, float]] = []
                for z, t_z, cool_err, heat_err, _, fh_act, _, _ in zone_evals:
                    if heat_err > 0.0 or fh_act > 0.015:
                        dt_heat = max(VAV_MAX_DISCHARGE_K - t_z, 4.0)
                        flow_p = (z["area_m2"] / ZONE_FLOW_AREA_DIVISOR) * (HEAT_FLOW_KP * heat_err / dt_heat)
                        flow_req = flow_p + fh_act
                        d_raw = flow_req / fl_max_cur
                        if d_raw <= MIN_DAMPER_FLOOR and heat_err < 0.40:
                            damper = 0.0
                            reheat = float(
                                np.clip(
                                    max(d_raw / MIN_DAMPER_FLOOR, heat_err / z["reheat_full_k"]),
                                    0.0,
                                    1.0,
                                )
                            )
                        else:
                            reheat = 1.0
                            damper = float(np.clip(d_raw, MIN_DAMPER_FLOOR, self.cfg.max_heat_damper))
                        heat_damper_positions.append((damper, heat_err))
                    elif cool_err > 0.0 and t_mixed_est is not None and t_mixed_est < t_z - 1.0:
                        dt_free = max(t_z - t_mixed_est, 2.5)
                        flow_free = (z["area_m2"] / ZONE_FLOW_AREA_DIVISOR) * (0.65 * cool_err / dt_free)
                        damper = float(np.clip(flow_free / fl_max_cur, 0.0, 1.0))
                        reheat = 0.0
                    else:
                        damper = 0.0
                        reheat = 0.0
                    reheat_norm = 2.0 * reheat - 1.0
                    if z["reheat_idx"] is not None and reheat_norm > max_ahu_reheat_norm:
                        max_ahu_reheat_norm = reheat_norm
                    heating_cmds.append((z, damper, reheat_norm, heat_err))

                if max_ahu_reheat_norm <= -0.99:
                    if (
                        (active_hold_mode or unocc_frost_mode)
                        and self.ahu_is_on[i]
                        and self.ahu_state_steps[i] < MIN_ON_STEPS
                    ):
                        self._hold_ahu_min_on_idle(i, continuous, discrete, ctrl)
                    else:
                        if active_hold_mode:
                            self.ahu_coasting[i] = True
                        self._shut_ahu_off(i, discrete, ctrl)
                    continue

                if max_heat > max_heat_global:
                    max_heat_global = max_heat
                if oat is not None:
                    min_heating_oat = oat if min_heating_oat is None else min(min_heating_oat, oat)
                self._set_ahu_run(i, True, discrete, ctrl)

                # Heating-only AHU: chiller OFF in cold/mild ambient, capped supply temp in hot OAT to avoid desert ping-pong.
                u = 1.0
                if hot_oat and inside_temps:
                    t_mixed_est = 0.7 * float(np.mean(inside_temps)) + 0.3 * float(oat)
                    if (
                        t_mixed_est > self.comfort_temp_window[1] - 0.5
                        and max(inside_temps) > self.comfort_temp_window[0] + 1.0
                    ):
                        u = self._t_sup_to_norm(self.comfort_temp_window[1] - 0.5)

                # Tier 3: Capped Heating T&R (200 Pa -> 500 Pa cap when a cold zone damper saturates).
                heat_starving = any(d >= 0.90 and err > 1.0 for d, err in heat_damper_positions)
                if heat_starving:
                    p_norm = min(HEAT_PRESSURE_CAP_NORM, self.ahu_pressure_norm[i] + self.cfg.p_step_up)
                else:
                    p_norm = max(-1.0, self.ahu_pressure_norm[i] - self.cfg.p_step_down)
                self.ahu_pressure_norm[i] = p_norm
                new_p_pa = max(
                    (p_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA,
                    MIN_STATIC_PRESSURE_PA,
                )

                for z, damper, reheat_norm, _ in heating_cmds:
                    if z["damper_idx"] is not None:
                        continuous[z["damper_idx"]] = 2.0 * damper - 1.0
                    if z["reheat_idx"] is not None:
                        continuous[z["reheat_idx"]] = reheat_norm
                        if reheat_norm > -0.99:
                            eff_d = max(MIN_DAMPER_FLOOR, damper)
                            max_reheat_flow_ratio = max(
                                max_reheat_flow_ratio,
                                eff_d * float(np.sqrt(new_p_pa / MIN_STATIC_PRESSURE_PA)),
                            )

                continuous[ctrl["temp_idx"]] = u
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = p_norm
                if ctrl["recirc_idx"] is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0

        # Keep HWS OFF and lock water_temp = -1.0 (310 K) when no VAV requests reheat.
        max_reheat = max((float(continuous[idx]) for idx in self.all_reheat_indices), default=-1.0)
        if max_reheat > -0.99:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1
            mean_sf = float(np.mean(all_heat_shortfalls)) if all_heat_shortfalls else 0.0
            max_reheat_01 = 0.5 * (max_reheat + 1.0)
            frac = float(
                np.clip(
                    max(
                        mean_sf / 3.0,
                        max_reheat_01 * self.cfg.hws_min_frac,
                        1.0 if max_heat_global > 1.5 else 0.0,
                    ),
                    0.0,
                    1.0,
                )
            )
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            if self.water_pressure_idx is not None:
                eff_oat = min_heating_oat if min_heating_oat is not None else 265.0
                t_w_target = 310.0 + frac * 40.0
                t_mix_worst = min(295.0, 0.7 * (self.comfort_temp_window[0] + 0.5) + 0.3 * eff_oat)
                c_a_max = AIR_CA_AT_200PA_FULL_D * max_reheat_flow_ratio
                c_w_req = (
                    1.03
                    * c_a_max
                    * max(0.0, VAV_MAX_DISCHARGE_K - t_mix_worst)
                    / max(t_w_target - t_mix_worst, 15.0)
                )
                dp_bar = float(np.clip((c_w_req / WATER_COIL_CW_PER_SQRT_BAR) ** 2, 0.4, 14.0))
                continuous[self.water_pressure_idx] = np.float32(2.0 * (dp_bar / HWS_MAX_DP_BAR) - 1.0)
        else:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0

        np.clip(continuous, -1.0, 1.0, out=continuous)
        return {"continuous_action": continuous, "discrete_action": discrete}
