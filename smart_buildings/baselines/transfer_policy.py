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
        self.supervisor.reset()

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

    def _effective_zone_band(
        self,
        obs: np.ndarray,
        zone: dict[str, Any],
        mode: SupervisoryMode,
        oat: float | None = None,
    ) -> tuple[float, float]:
        if mode in (SupervisoryMode.UNOCCUPIED_OFF, SupervisoryMode.HOLIDAY_RELEASE):
            frost_floor = self.cfg.eco_frost_temp_k
            if oat is None:
                # Fallback lookup across AHUs if caller did not pass OAT directly.
                for ctrl in self.ahu_controllers:
                    if zone in ctrl["zones"]:
                        oat = self._read_ahu_oat(obs, ctrl)
                        break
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
            # Target comfort window directly since night setpoint sensors still read eco bounds.
            return self.comfort_temp_window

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

        # Safe default: dampers/reheat/pressures/water_temp at floor (-1), recirc max (1), run cmds off (0).
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        all_heat_shortfalls: list[float] = []
        max_heat_global = 0.0

        for i, ctrl in enumerate(self.ahu_controllers):
            zones = ctrl["zones"]
            if not zones:
                continue

            oat = self._read_ahu_oat(obs, ctrl)
            zone_evals: list[tuple[dict[str, Any], float, float]] = []
            inside_temps: list[float] = []
            max_cool = 0.0
            max_heat = 0.0
            hi_band_ref = self.comfort_temp_window[1]
            lo_band_ref = self.comfort_temp_window[0]

            for z in zones:
                t_z = self._denormalize_zone_temp(obs[z["temp_obs_idx"]])
                if not np.isfinite(t_z):
                    continue
                lo_eff, hi_eff = self._effective_zone_band(obs, z, mode, oat=oat)
                cool_err = max(0.0, t_z - hi_eff)
                heat_err = max(0.0, lo_eff - t_z)
                zone_evals.append((z, cool_err, heat_err))
                inside_temps.append(t_z)
                all_heat_shortfalls.append(heat_err)
                if cool_err > max_cool:
                    max_cool = cool_err
                    hi_band_ref = hi_eff
                    lo_band_ref = lo_eff
                if heat_err > max_heat:
                    max_heat = heat_err

            if max_cool == 0.0 and max_heat == 0.0:
                self.ahu_pressure_norm[i] = max(-1.0, self.ahu_pressure_norm[i] - self.cfg.p_step_down)
                if 0 <= ctrl["run_discrete_idx"] < self.n_discrete:
                    discrete[ctrl["run_discrete_idx"]] = 0
                continue

            damper_positions: list[tuple[float, float]] = []
            if max_cool > 0.0:
                if 0 <= ctrl["run_discrete_idx"] < self.n_discrete:
                    discrete[ctrl["run_discrete_idx"]] = 1
                # Cooling AHU stays in cooling; cold zones on same AHU use VAV reheat at min damper.
                t_sup = float(
                    np.clip(
                        hi_band_ref - self.cfg.cool_gain * max_cool,
                        SUPPLY_AIR_MIN_K,
                        hi_band_ref - 0.8,
                    )
                )
                u = float(
                    np.clip(
                        2.0 * (t_sup - SUPPLY_AIR_MIN_K) / (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K) - 1.0,
                        -1.0,
                        1.0,
                    )
                )
                for z, cool_err, heat_err in zone_evals:
                    if cool_err > 0.0:
                        damper = min(1.0, cool_err / z["damper_full_k"])
                        reheat = 0.0
                    elif heat_err > 0.0:
                        damper = 0.0
                        reheat = min(1.0, heat_err / z["reheat_full_k"])
                    else:
                        damper = 0.0
                        reheat = 0.0
                    if z["damper_idx"] is not None:
                        continuous[z["damper_idx"]] = 2.0 * damper - 1.0
                    if z["reheat_idx"] is not None:
                        continuous[z["reheat_idx"]] = 2.0 * reheat - 1.0
                    damper_positions.append((damper, max(cool_err, heat_err)))
            else:
                # Heating-only AHU: align turn-on with HWS reheat threshold so AHU never blows unheated OA while HWS is OFF.
                heating_cmds: list[tuple[dict[str, Any], float, float, float]] = []
                max_ahu_reheat_norm = -1.0
                for z, _, heat_err in zone_evals:
                    if heat_err > 0.0:
                        reheat = min(1.0, heat_err / z["reheat_full_k"])
                        if self.cfg.max_heat_damper > 0.0 and (
                            reheat >= self.cfg.reheat_expand_thresh or heat_err > 1.5
                        ):
                            excess = max(
                                heat_err - self.cfg.reheat_expand_thresh * z["reheat_full_k"],
                                heat_err - 1.5,
                                0.0,
                            )
                            damper = min(
                                self.cfg.max_heat_damper,
                                excess / max(1.0, 0.5 * z["damper_full_k"]),
                            )
                        else:
                            damper = 0.0
                    else:
                        damper = 0.0
                        reheat = 0.0
                    reheat_norm = 2.0 * reheat - 1.0
                    if z["reheat_idx"] is not None and reheat_norm > max_ahu_reheat_norm:
                        max_ahu_reheat_norm = reheat_norm
                    heating_cmds.append((z, damper, reheat_norm, heat_err))

                if max_ahu_reheat_norm <= -0.99:
                    self.ahu_pressure_norm[i] = max(-1.0, self.ahu_pressure_norm[i] - self.cfg.p_step_down)
                    if 0 <= ctrl["run_discrete_idx"] < self.n_discrete:
                        discrete[ctrl["run_discrete_idx"]] = 0
                    continue

                if max_heat > max_heat_global:
                    max_heat_global = max_heat
                if 0 <= ctrl["run_discrete_idx"] < self.n_discrete:
                    discrete[ctrl["run_discrete_idx"]] = 1

                # Heating-only AHU: Chiller OFF (u=1.0 -> 305 K), max recirculation, Dual-Max VAV.
                u = 1.0
                for z, damper, reheat_norm, heat_err in heating_cmds:
                    if z["damper_idx"] is not None:
                        continuous[z["damper_idx"]] = 2.0 * damper - 1.0
                    if z["reheat_idx"] is not None:
                        continuous[z["reheat_idx"]] = reheat_norm
                    damper_positions.append((damper, heat_err))

            continuous[ctrl["temp_idx"]] = u

            # Trim-and-Respond starting from the 200 Pa static pressure floor (-1.0).
            starving = any(
                (d >= self.cfg.damper_starve_thresh and err > 0.4) or err > 2.5
                for d, err in damper_positions
            )
            p_norm = self.ahu_pressure_norm[i]
            if starving:
                p_norm = min(1.0, p_norm + self.cfg.p_step_up)
            else:
                p_norm = max(-1.0, p_norm - self.cfg.p_step_down)
            self.ahu_pressure_norm[i] = p_norm
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = p_norm

            if ctrl["recirc_idx"] is not None:
                if max_cool > 0.0:
                    continuous[ctrl["recirc_idx"]] = self._economizer_recirculation(
                        obs, ctrl, inside_temps, u, p_norm, lo_band_ref
                    )
                else:
                    continuous[ctrl["recirc_idx"]] = 1.0

        # Keep HWS OFF and lock water_temp = -1.0 (310 K) when no VAV requests reheat.
        max_reheat = max((float(continuous[idx]) for idx in self.all_reheat_indices), default=-1.0)
        if max_reheat > -0.99:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = 1.0
            if self.water_temp_idx is not None:
                mean_sf = float(np.mean(all_heat_shortfalls)) if all_heat_shortfalls else 0.0
                max_reheat_01 = 0.5 * (max_reheat + 1.0)
                frac = float(
                    np.clip(
                        max(
                            mean_sf / 3.0,
                            max_reheat_01 * self.cfg.hws_min_frac,
                            1.0 if max_heat_global > 2.0 else 0.0,
                        ),
                        0.0,
                        1.0,
                    )
                )
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
        else:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0

        np.clip(continuous, -1.0, 1.0, out=continuous)
        return {"continuous_action": continuous, "discrete_action": discrete}
