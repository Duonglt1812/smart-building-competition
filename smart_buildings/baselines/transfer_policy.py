"""Standalone v2.1 HVAC control policy with PolicyConfig, Supervisory FSM, and building-wide NumPy execution."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from smart_buildings.baselines.g36_components import (
    LocalScheduleClock,
    PolicyConfig,
    STEP_MINUTES,
    SupervisoryMode,
    SupervisoryStateMachine,
    ThermalLeadTime,
    ThermalLeadTimeEstimator,
)
from smart_buildings.smart_control.simulator import building_utils

# Native ranges matching bounded action normalizers in generated scenario configs.
SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
STATIC_PRESSURE_MAX_PA = 2000.0
MIN_STATIC_PRESSURE_PA = 200.0
HWS_MAX_DP_BAR = 20.0
HWS_RANGE_MIN_K = 310.0
HWS_RANGE_SPAN_K = 40.0
T_SUP_COLD_SAT_MARGIN_K = 3.0
MIN_DAMPER_FLOOR = 0.10
ZONE_FLOW_AREA_DIVISOR = 50.0
VAV_MAX_AIRFLOW_M3S = 2.0
VAV_MAX_DISCHARGE_K = 308.15
HEAT_PRESSURE_CAP_NORM = -0.50
PRECOND_MAX_STEPS = 12
TOU_PRECOOL_OAT_THRESH_K = 295.0
OAT_EMA_ALPHA = 0.0035  # ~24h exponential moving average at 5-min steps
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
# COP / (fan_eff * rho * cp) = 3.5 / (0.9 * 1.2 * 1006) = 0.00322 K/Pa (0.644 K at 200 Pa).
ECON_K_PER_PA = 0.00322
CV_AREA_M2 = 0.04  # 20 cm x 20 cm control volume default
COLD_SETBACK_OAT_HIGH_K = 275.0
COLD_SETBACK_OAT_SPAN_K = 15.0  # Ramps from 275 K down to 260 K
RLS_MAX_HEAT_LEAD_MIN = 45.0
RLS_MAX_COOL_LEAD_MIN = 120.0
RLS_MAX_LEAD_TIME_MIN = max(RLS_MAX_HEAT_LEAD_MIN, RLS_MAX_COOL_LEAD_MIN)
RLS_ROLLOUT_INTERVAL_STEPS = 3
RLS_LUNCH_MIN_LEAD_MIN = 5.0
RLS_LUNCH_MAX_LEAD_MIN = 55.0
V31_PER_AHU_MAX_HEAT_LEAD_MIN = 120.0
V31_PER_AHU_MAX_COOL_LEAD_MIN = 120.0
V23_BLEED_WINDOW_MIN = 20.0
V23_BLEED_EMERGENCY_HEAT_ERR_K = 1.2
V23_BLEED_TANK_FLOOR_K = 342.0
V23_BLEED_CAP_FRAC = 0.80
V23_WEEKEND_DEEP_SETBACK_MIN = 720.0
V23_WEEKEND_DEEP_SETBACK_DROP_K = 6.0
V23_WEEKEND_DEEP_SETBACK_FLOOR_MIN_K = 265.0
V23_COOL_DECAY_DEADBAND_K = 0.05
V23_COOL_DECAY_MIN_OAT_K = 285.0


class TransferPolicy:
    """Vectorized per-zone HVAC controller with Supervisory State Machine, 200 Pa T&R, Economizer, TOU Pre-cool, and HWS Reset."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        config: PolicyConfig | None = None,
        use_rls: bool = True,
        thermal_estimator: ThermalLeadTimeEstimator | None = None,
        use_v23_bleed: bool | None = None,
        use_per_ahu_rls: bool | None = None,
        thermal_bank: Any | None = None,
        share_prior: bool = True,
        use_economic_mpc: bool | None = None,
        economic_planner: Any | None = None,
        use_v33_physics: bool | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.cfg = config or PolicyConfig()
        self.use_rls = bool(use_rls)
        self.use_v23_bleed = self.use_rls if use_v23_bleed is None else bool(use_v23_bleed)
        self.share_prior = bool(share_prior)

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
        self.hws_temp_sensor_idx = field_index.get("hws_supply_water_temperature_sensor")
        self.hod_sin_index = field_index.get("hod_sin_000")
        self.hod_cos_index = field_index.get("hod_cos_000")
        self.dow_sin_index = field_index.get("dow_sin_000")
        self.dow_cos_index = field_index.get("dow_cos_000")

        self.room_areas_m2: dict[str, float] = {}
        self.room_exterior_exposure: dict[str, float] = {}
        self.room_area_scales = self._compute_room_area_scales()
        self._build_ahu_mapping(field_index)
        self._build_vector_arrays()

        self.supervisor = SupervisoryStateMachine(
            self.cfg,
            morning_start_hour=self.morning_start_hour,
            evening_start_hour=self.evening_start_hour,
        )
        self.clock = LocalScheduleClock(
            morning_start_hour=self.morning_start_hour,
            evening_start_hour=self.evening_start_hour,
        )
        if not self.use_rls or self.n_ahu < 1:
            self.use_per_ahu_rls = False
        elif use_per_ahu_rls is not None:
            self.use_per_ahu_rls = bool(use_per_ahu_rls)
        elif thermal_bank is not None:
            self.use_per_ahu_rls = True
        else:
            self.use_per_ahu_rls = bool(self.use_v23_bleed and thermal_estimator is None)

        self._thermal_estimator: ThermalLeadTimeEstimator | None = None
        self._thermal_bank: Any | None = None
        if self.use_per_ahu_rls:
            if thermal_bank is not None:
                self._thermal_bank = thermal_bank
            else:
                try:
                    from smart_buildings.baselines.online_sysid import PerAHUThermalBank

                    self._thermal_bank = PerAHUThermalBank(
                        n_ahu=self.n_ahu,
                        forget_lambda=0.9985,
                        theta_prior=(0.0, 0.05, 0.08, -0.08),
                        idle_leak=0.0005,
                        bias_bound=0.08,
                        share_prior=self.share_prior,
                        sharing_strength=0.0005,
                        max_gap_min=float(STEP_MINUTES),
                    )
                except ImportError:
                    self._thermal_bank = None
                    self.use_per_ahu_rls = False
        elif self.use_rls:
            if thermal_estimator is not None:
                self._thermal_estimator = thermal_estimator
            else:
                try:
                    from smart_buildings.baselines.online_sysid import OnlineThermalRLS

                    self._thermal_estimator = OnlineThermalRLS(
                        forget_lambda=0.9985,
                        theta_prior=(0.0, 0.05, 0.08, -0.08),
                        idle_leak=0.0005,
                        bias_bound=0.08,
                    )
                except ImportError:
                    self._thermal_estimator = None
        if use_economic_mpc is False or self.n_ahu < 1 or self._n_zones < 1:
            self.use_economic_mpc = False
        elif use_economic_mpc is True or economic_planner is not None:
            self.use_economic_mpc = True
        else:
            self.use_economic_mpc = bool(self.use_per_ahu_rls)

        if not self.use_economic_mpc:
            self.use_v33_physics = False
        elif use_v33_physics is not None:
            self.use_v33_physics = bool(use_v33_physics)
        else:
            self.use_v33_physics = True

        self._economic_planner: Any | None = None
        if self.use_economic_mpc:
            if economic_planner is not None:
                self._economic_planner = economic_planner
            elif self.use_v33_physics:
                try:
                    from smart_buildings.baselines.economic_mpc import JointPhysicsPlanner

                    self._economic_planner = JointPhysicsPlanner()
                except ImportError:
                    try:
                        from smart_buildings.baselines.economic_mpc import GreyBoxEconomicPlanner

                        self._economic_planner = GreyBoxEconomicPlanner()
                        self.use_v33_physics = False
                    except ImportError:
                        self._economic_planner = None
                        self.use_economic_mpc = False
                        self.use_v33_physics = False
            else:
                try:
                    from smart_buildings.baselines.economic_mpc import GreyBoxEconomicPlanner

                    self._economic_planner = GreyBoxEconomicPlanner()
                except ImportError:
                    self._economic_planner = None
                    self.use_economic_mpc = False
        self.reset()

    def _compute_room_area_scales(self) -> dict[str, float]:
        """Compute normalized floor-area scale [0.15, 1.0] and exterior wall exposure per room."""
        floor_plan = self.metadata.get("floor_plan")
        if floor_plan is None:
            return {}
        zone_map = self.metadata.get("zone_map")
        effective_zone_map = zone_map if zone_map is not None else floor_plan
        try:
            room_dict, exterior_walls, *_ = building_utils.construct_building_data_types(
                floor_plan=np.asarray(floor_plan),
                zone_map=np.asarray(effective_zone_map),
            )
        except Exception:
            return {}

        ext_mask = np.asarray(exterior_walls) != 0
        grid_h, grid_w = ext_mask.shape
        edge_len_m = math.sqrt(CV_AREA_M2)
        scales: dict[str, float] = {}
        for room_id, coords in room_dict.items():
            area_m2 = len(coords) * CV_AREA_M2
            self.room_areas_m2[room_id] = float(area_m2)
            scales[room_id] = min(1.0, max(0.15, area_m2 / 100.0))
            if coords:
                rc = np.asarray(coords, dtype=np.intp)
                rr = rc[:, 0]
                cc = rc[:, 1]
                ext_faces = (
                    int(ext_mask[np.maximum(0, rr - 1), cc][rr > 0].sum())
                    + int(ext_mask[np.minimum(grid_h - 1, rr + 1), cc][rr + 1 < grid_h].sum())
                    + int(ext_mask[rr, np.maximum(0, cc - 1)][cc > 0].sum())
                    + int(ext_mask[rr, np.minimum(grid_w - 1, cc + 1)][cc + 1 < grid_w].sum())
                )
                ext_wall_m = float(ext_faces) * edge_len_m
                self.room_exterior_exposure[room_id] = min(1.0, ext_wall_m / max(area_m2, 1.0))
            else:
                self.room_exterior_exposure[room_id] = 0.25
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
                        "ext_exposure": self.room_exterior_exposure.get(room, 0.25),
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

    def _build_vector_arrays(self) -> None:
        """Pre-allocate building-wide contiguous NumPy arrays and reduceat offsets."""
        flat_zones: list[dict[str, Any]] = []
        ahu_slices: list[tuple[int, int]] = []
        ahu_starts: list[int] = []
        nonempty_ahu: list[int] = []
        zone_ahu_idx: list[int] = []
        ahu_n_zones: list[float] = []

        for i, ctrl in enumerate(self.ahu_controllers):
            start = len(flat_zones)
            zones = ctrl["zones"]
            flat_zones.extend(zones)
            end = len(flat_zones)
            ahu_slices.append((start, end))
            if end > start:
                k_ne = len(nonempty_ahu)
                nonempty_ahu.append(i)
                ahu_starts.append(start)
                zone_ahu_idx.extend([k_ne] * (end - start))
                ahu_n_zones.append(float(end - start))

        self._n_zones = len(flat_zones)
        self._ahu_slices = ahu_slices
        self._nonempty_ahu = nonempty_ahu
        self._n_ne = len(nonempty_ahu)
        self._ahu_starts = np.array(ahu_starts, dtype=np.intp)
        self._ahu_n_zones_arr = np.array(ahu_n_zones, dtype=np.float64)
        self._zone_ahu_idx = np.array(zone_ahu_idx, dtype=np.intp)

        self._z_temp_idx = np.array([z["temp_obs_idx"] for z in flat_zones], dtype=np.intp)
        self._z_has_heat_sp = np.array([z["heat_sp_idx"] is not None for z in flat_zones], dtype=bool)
        self._z_has_cool_sp = np.array([z["cool_sp_idx"] is not None for z in flat_zones], dtype=bool)
        self._all_have_sp = bool(self._z_has_heat_sp.all() and self._z_has_cool_sp.all())
        self._z_heat_sp_idx = np.array(
            [z["heat_sp_idx"] if z["heat_sp_idx"] is not None else 0 for z in flat_zones],
            dtype=np.intp,
        )
        self._z_cool_sp_idx = np.array(
            [z["cool_sp_idx"] if z["cool_sp_idx"] is not None else 0 for z in flat_zones],
            dtype=np.intp,
        )
        self._z_flow_scale = np.array(
            [z["area_m2"] / ZONE_FLOW_AREA_DIVISOR for z in flat_zones], dtype=np.float64
        )
        self._z_boost = np.array(
            [self.cfg.small_zone_boost * (1.0 - z["area_scale"]) for z in flat_zones],
            dtype=np.float64,
        )
        self._z_ext_exposure = np.array(
            [z["ext_exposure"] for z in flat_zones], dtype=np.float64
        )
        self._z_reheat_full_k = np.array(
            [z["reheat_full_k"] for z in flat_zones], dtype=np.float64
        )
        self._z_margin_heat = self.cfg.margin_heat_k + self._z_boost
        self._z_margin_cool = self.cfg.margin_cool_k + self._z_boost

        d_raw = [z["damper_idx"] for z in flat_zones]
        r_raw = [z["reheat_idx"] for z in flat_zones]
        self._z_has_damper = np.array([idx is not None for idx in d_raw], dtype=bool)
        self._z_has_reheat = np.array([idx is not None for idx in r_raw], dtype=bool)
        self._all_have_damper = bool(self._z_has_damper.all())
        self._all_have_reheat = bool(self._z_has_reheat.all())
        self._z_damper_act_idx = np.array([idx for idx in d_raw if idx is not None], dtype=np.intp)
        self._z_reheat_act_idx = np.array([idx for idx in r_raw if idx is not None], dtype=np.intp)

        self._cont_template = np.full(self.n_continuous, -1.0, dtype=np.float32)
        for idx in self.recirculation_indices:
            self._cont_template[idx] = 1.0
        self._all_reheat_idx_arr = np.array(self.all_reheat_indices, dtype=np.intp)
        self._ahu_run_disc_idx = np.array(
            [
                self.ahu_controllers[i]["run_discrete_idx"]
                for i in self._nonempty_ahu
                if 0 <= self.ahu_controllers[i]["run_discrete_idx"] < self.n_discrete
            ],
            dtype=np.intp,
        )
        self._ahu_temp_cont_idx = np.array(
            [
                self.ahu_controllers[i]["temp_idx"]
                for i in self._nonempty_ahu
                if 0 <= self.ahu_controllers[i]["run_discrete_idx"] < self.n_discrete
            ],
            dtype=np.intp,
        )

        self._fl_max_200 = VAV_MAX_AIRFLOW_M3S * math.sqrt(
            MIN_STATIC_PRESSURE_PA / STATIC_PRESSURE_MAX_PA
        )

        # Pre-allocated arrays for O(1)-allocation per-AHU telemetry and final effort extraction.
        self._nonempty_ahu_arr = np.array(nonempty_ahu, dtype=np.intp)
        self._ahu_run_disc_idx_full = np.array(
            [ctrl["run_discrete_idx"] for ctrl in self.ahu_controllers], dtype=np.intp
        )
        self._ahu_has_run_disc = (self._ahu_run_disc_idx_full >= 0) & (
            self._ahu_run_disc_idx_full < self.n_discrete
        )
        self._ahu_run_disc_safe = np.where(self._ahu_has_run_disc, self._ahu_run_disc_idx_full, 0)
        self._ahu_temp_cont_idx_full = np.array(
            [ctrl["temp_idx"] for ctrl in self.ahu_controllers], dtype=np.intp
        )
        self._ahu_has_temp_cont = (self._ahu_temp_cont_idx_full >= 0) & (
            self._ahu_temp_cont_idx_full < self.n_continuous
        )
        self._ahu_temp_cont_safe = np.where(self._ahu_has_temp_cont, self._ahu_temp_cont_idx_full, 0)
        self._z_reheat_act_idx_full = np.array(
            [idx if idx is not None else 0 for idx in r_raw], dtype=np.intp
        )
        self._ahu_n_reheat_arr = (
            np.add.reduceat(self._z_has_reheat.astype(np.float64), self._ahu_starts)
            if self._n_ne > 0
            else np.empty(0, dtype=np.float64)
        )
        self._ahu_t_min_buf = np.full(self.n_ahu, np.nan, dtype=np.float64)
        self._ahu_t_max_buf = np.full(self.n_ahu, np.nan, dtype=np.float64)
        self._ahu_t_mean_buf = np.full(self.n_ahu, np.nan, dtype=np.float64)
        self._ahu_oat_buf = np.full(self.n_ahu, np.nan, dtype=np.float64)
        self._ahu_u_heat_buf = np.zeros(self.n_ahu, dtype=np.float64)
        self._ahu_u_cool_buf = np.zeros(self.n_ahu, dtype=np.float64)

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
        self._zone_cool_int = np.zeros(self._n_zones, dtype=np.float64)
        self._zone_heat_int = np.zeros(self._n_zones, dtype=np.float64)
        self.precond_steps: int = 0
        self._oat_ema: float | None = None
        self.supervisor.reset()
        self.clock.reset()
        self._prev_u_heat: float = 0.0
        self._prev_u_cool: float = 0.0
        self._pending_rls_obs: tuple[float, float, float, float] | None = None
        self._rls_eval_counter: int = 0
        self._rls_lunch_eval_counter: int = 0
        self._cached_morning_lead: ThermalLeadTime | None = None
        self._cached_lunch_lead: ThermalLeadTime | None = None
        self._active_lead_time_min: float = 0.0
        self._active_lead_dir: str = "none"
        self._pending_bank_obs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._cached_ahu_morning_leads: list[ThermalLeadTime] | None = None
        self._cached_ahu_lunch_leads: list[ThermalLeadTime] | None = None
        self._cached_ahu_valid_mask: np.ndarray | None = None
        self._cached_ahu_lunch_valid_mask: np.ndarray | None = None
        self._ahu_morning_latched = np.zeros(self.n_ahu, dtype=bool)
        self._ahu_morning_lead_min = np.zeros(self.n_ahu, dtype=np.float64)
        self._ahu_morning_start_gap = np.zeros(self.n_ahu, dtype=np.float64)
        self._ahu_morning_dir: list[str] = ["none"] * self.n_ahu
        if self._thermal_estimator is not None and hasattr(self._thermal_estimator, "reset"):
            self._thermal_estimator.reset()
        if self._thermal_bank is not None and hasattr(self._thermal_bank, "reset"):
            self._thermal_bank.reset()
        if hasattr(self, "_economic_planner") and self._economic_planner is not None and hasattr(
            self._economic_planner, "reset"
        ):
            self._economic_planner.reset()

    def _set_ahu_run(
        self, i: int, on: bool, discrete: np.ndarray, ctrl: dict[str, Any]
    ) -> None:
        if self.ahu_is_on[i] == on:
            self.ahu_state_steps[i] += 1
        else:
            self.ahu_is_on[i] = on
            self.ahu_state_steps[i] = 1
        run_idx = ctrl["run_discrete_idx"]
        if 0 <= run_idx < self.n_discrete:
            discrete[run_idx] = 1 if on else 0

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
        norm = 2.0 * (t_sup - SUPPLY_AIR_MIN_K) / (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K) - 1.0
        return 1.0 if norm > 1.0 else (-1.0 if norm < -1.0 else norm)

    @staticmethod
    def _cyclic_to_index(sin_val: float, cos_val: float, period: int) -> int:
        angle = math.atan2(sin_val, cos_val)
        if angle < 0.0:
            angle += 2.0 * math.pi
        return int(math.floor(period * angle / (2.0 * math.pi)))

    def _read_schedule_signals(
        self, obs: np.ndarray
    ) -> tuple[bool, bool, float | None, int | None]:
        """Prefer timezone-local comfort_mode flags; fall back to hod/dow when absent."""
        hour: int | None = None
        day: int | None = None
        if self.hod_sin_index is not None and self.hod_cos_index is not None:
            hour = self._cyclic_to_index(
                float(obs[self.hod_sin_index]), float(obs[self.hod_cos_index]), 24
            )
        if self.dow_sin_index is not None and self.dow_cos_index is not None:
            day = self._cyclic_to_index(
                float(obs[self.dow_sin_index]), float(obs[self.dow_cos_index]), 7
            )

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
        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
            return lo_default, hi_default
        return lo, hi

    def _read_ahu_oat(self, obs: np.ndarray, ctrl: dict[str, Any]) -> float | None:
        oat_idx = ctrl.get("oat_idx")
        if oat_idx is None:
            return None
        oat = float(obs[oat_idx])
        return oat if math.isfinite(oat) else None

    def _resolve_zone_oat(
        self, obs: np.ndarray, zone: dict[str, Any], oat: float | None
    ) -> float | None:
        if oat is not None:
            return oat
        for ctrl in self.ahu_controllers:
            if zone in ctrl["zones"]:
                return self._read_ahu_oat(obs, ctrl)
        return None

    def _frost_floor_from_oat(self, oat: float | None) -> float:
        frost_floor = self.cfg.eco_frost_temp_k
        if oat is not None and math.isfinite(oat) and oat < COLD_SETBACK_OAT_HIGH_K:
            raw_alpha = (COLD_SETBACK_OAT_HIGH_K - oat) / COLD_SETBACK_OAT_SPAN_K
            cold_alpha = 1.0 if raw_alpha > 1.0 else (0.0 if raw_alpha < 0.0 else raw_alpha)
            target_floor = max(
                frost_floor,
                self.comfort_temp_window[0] - self.cfg.cold_setback_max_drop_k,
            )
            frost_floor = frost_floor + cold_alpha * (target_floor - frost_floor)
        return frost_floor

    def _precond_band(self, oat_ref: float | None) -> tuple[float, float]:
        if self.precond_steps < 6:
            return self.cfg.eco_frost_temp_k, 330.0
        c_lo, c_hi = self.comfort_temp_window
        if (
            oat_ref is not None
            and math.isfinite(oat_ref)
            and oat_ref > TOU_PRECOOL_OAT_THRESH_K
            and self.cfg.precool_tou_delta_k > 0.0
        ):
            progress = min(1.0, (self.precond_steps - 3) / 9.0)
            return self.cfg.eco_frost_temp_k, c_hi - self.cfg.precool_tou_delta_k * progress
        progress = min(1.0, (self.precond_steps - 5) / float(PRECOND_MAX_STEPS - 5))
        return c_lo - 6.0 * (1.0 - progress), c_hi + 2.5 * (1.0 - progress)

    def _effective_zone_band(
        self,
        obs: np.ndarray,
        zone: dict[str, Any],
        mode: SupervisoryMode,
        oat: float | None = None,
    ) -> tuple[float, float]:
        if mode in (SupervisoryMode.UNOCCUPIED_OFF, SupervisoryMode.HOLIDAY_RELEASE):
            return self._frost_floor_from_oat(self._resolve_zone_oat(obs, zone, oat)), 330.0

        if mode == SupervisoryMode.PRE_CONDITIONING:
            oat_v = self._oat_ema if self._oat_ema is not None else self._resolve_zone_oat(obs, zone, oat)
            return self._precond_band(oat_v)

        s_lo, s_hi = self._read_zone_sensor_band(obs, zone)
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

        zone_boost = self.cfg.small_zone_boost * (1.0 - zone.get("area_scale", 1.0))
        lo_eff = s_lo + self.cfg.margin_heat_k + zone_boost
        hi_eff = s_hi - self.cfg.margin_cool_k - zone_boost
        if lo_eff >= hi_eff:
            mid = 0.5 * (s_lo + s_hi)
            return mid - 0.05, mid + 0.05
        return lo_eff, hi_eff

    @staticmethod
    def _economizer_recirculation_from_scalars(
        oat: float | None,
        inside: float,
        u: float,
        p_norm: float,
    ) -> float:
        """Compute normalized recirculation [-1, 1] using 0.644 K (@200 Pa) breakeven without band_lo clamp."""
        if oat is None or not math.isfinite(oat) or oat >= inside:
            return 1.0
        pressure_pa = max((p_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA, MIN_STATIC_PRESSURE_PA)
        if (inside - oat) <= pressure_pa * ECON_K_PER_PA:
            return 1.0
        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K)
        if inside <= target:
            return 1.0
        outside_frac = (inside - target) / (inside - oat)
        recirc = 1.0 - outside_frac
        recirc = 1.0 if recirc > 1.0 else (0.0 if recirc < 0.0 else recirc)
        return 2.0 * recirc - 1.0

    def _economizer_recirculation(
        self,
        obs: np.ndarray,
        ctrl: dict[str, Any],
        inside_temps: list[float] | np.ndarray,
        u: float,
        p_norm: float,
        band_lo: float = 0.0,
    ) -> float:
        oat_idx = ctrl["oat_idx"]
        if oat_idx is None or len(inside_temps) == 0:
            return 1.0
        oat = float(obs[oat_idx])
        inside = float(np.mean(inside_temps))
        return self._economizer_recirculation_from_scalars(oat, inside, u, p_norm)

    def _compute_all_zone_bands(
        self,
        obs_arr: np.ndarray,
        mode: SupervisoryMode,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (s_lo, s_hi, lo_eff, hi_eff) across all zones in one vectorized NumPy pass."""
        c_lo, c_hi = self.comfort_temp_window
        if self._all_have_sp:
            s_lo = obs_arr[self._z_heat_sp_idx]
            s_hi = obs_arr[self._z_cool_sp_idx]
        else:
            s_lo = np.where(self._z_has_heat_sp, obs_arr[self._z_heat_sp_idx], c_lo)
            s_hi = np.where(self._z_has_cool_sp, obs_arr[self._z_cool_sp_idx], c_hi)

        # In common finite valid path, np.isfinite checks are very cheap on N_z (~85).
        bad_sp = (~np.isfinite(s_lo)) | (~np.isfinite(s_hi)) | (s_hi <= s_lo)
        if np.any(bad_sp):
            s_lo = np.where(bad_sp, c_lo, s_lo)
            s_hi = np.where(bad_sp, c_hi, s_hi)

        if self.supervisor.prev_comfort_now:
            s_lo = np.maximum(s_lo, c_lo)
            s_hi = np.minimum(s_hi, c_hi)
            crossed = s_lo >= s_hi
            if np.any(crossed):
                s_lo = np.where(crossed, c_lo, s_lo)
                s_hi = np.where(crossed, c_hi, s_hi)

        if mode == SupervisoryMode.PRE_DEPARTURE_COAST:
            return s_lo, s_hi, s_lo, s_hi

        if mode == SupervisoryMode.LUNCH_VACANCY:
            relax = self.cfg.lunch_relax_k
            s_lo = s_lo - relax
            s_hi = s_hi + relax
            return s_lo, s_hi, s_lo, s_hi

        lo_eff = s_lo + self._z_margin_heat
        hi_eff = s_hi - self._z_margin_cool
        if np.any(lo_eff >= hi_eff):
            mid = 0.5 * (s_lo + s_hi)
            narrow = lo_eff >= hi_eff
            lo_eff = np.where(narrow, mid - 0.05, lo_eff)
            hi_eff = np.where(narrow, mid + 0.05, hi_eff)
        return s_lo, s_hi, lo_eff, hi_eff

    def _emit_hws_command(
        self,
        continuous: np.ndarray,
        discrete: np.ndarray,
        max_reheat_flow_ratio: float,
        min_heating_oat: float | None,
        mean_sf: float = 0.0,
        max_heat_global: float = 0.0,
        tank_bleed_active: bool = False,
        hws_tank_temp_k: float | None = None,
        bleed_tank_floor_k: float = V23_BLEED_TANK_FLOOR_K,
    ) -> dict[str, Any]:
        c_lo_win = self.comfort_temp_window[0]
        if len(self._all_reheat_idx_arr) > 0:
            max_reheat = float(continuous[self._all_reheat_idx_arr].max())
        else:
            max_reheat = -1.0

        if max_reheat > -0.99:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1
            max_reheat_01 = 0.5 * (max_reheat + 1.0)
            if tank_bleed_active and max_heat_global <= V23_BLEED_EMERGENCY_HEAT_ERR_K:
                if hws_tank_temp_k is None or hws_tank_temp_k > bleed_tank_floor_k:
                    # Pure 0 W burner bleed while tank stays above the morning-recovery floor (332 K).
                    if self.water_temp_idx is not None:
                        continuous[self.water_temp_idx] = np.float32(-1.0)
                    t_w_target = (
                        min(
                            HWS_RANGE_MIN_K + HWS_RANGE_SPAN_K,
                            max(HWS_RANGE_MIN_K, hws_tank_temp_k),
                        )
                        if hws_tank_temp_k is not None
                        else 342.0
                    )
                else:
                    # Warm-floor hold (<= 332 K) without 350 K spike so next-morning recovery stays safe.
                    frac = min(
                        V23_BLEED_CAP_FRAC,
                        max(0.0, mean_sf / 3.0, max_reheat_01 * self.cfg.hws_min_frac),
                    )
                    if self.water_temp_idx is not None:
                        continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
                    t_w_target = HWS_RANGE_MIN_K + frac * HWS_RANGE_SPAN_K
            else:
                frac = min(
                    1.0,
                    max(
                        0.0,
                        mean_sf / 3.0,
                        max_reheat_01 * self.cfg.hws_min_frac,
                        1.0 if max_heat_global > 1.5 else 0.0,
                    ),
                )
                if self.water_temp_idx is not None:
                    continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
                t_w_target = HWS_RANGE_MIN_K + frac * HWS_RANGE_SPAN_K
            if self.water_pressure_idx is not None:
                eff_oat = min_heating_oat if min_heating_oat is not None else 265.0
                t_mix_worst = min(295.0, 0.7 * (c_lo_win + 0.5) + 0.3 * eff_oat)
                c_a_max = AIR_CA_AT_200PA_FULL_D * max_reheat_flow_ratio
                c_w_req = (
                    1.03
                    * c_a_max
                    * max(0.0, VAV_MAX_DISCHARGE_K - t_mix_worst)
                    / max(t_w_target - t_mix_worst, 15.0)
                )
                dp_bar = min(14.0, max(0.4, (c_w_req / WATER_COIL_CW_PER_SQRT_BAR) ** 2))
                continuous[self.water_pressure_idx] = np.float32(2.0 * (dp_bar / HWS_MAX_DP_BAR) - 1.0)
        else:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0

        continuous.clip(-1.0, 1.0, out=continuous)
        if self._thermal_bank is not None and self._pending_bank_obs is not None:
            ahu_u_heat, ahu_u_cool = self._compute_ahu_final_efforts(continuous, discrete)
            b_t_min, b_t_max, b_t_mean, b_oat = self._pending_bank_obs
            self._pending_bank_obs = None
            self._thermal_bank.update_all(
                b_t_min,
                b_t_max,
                b_t_mean,
                b_oat,
                ahu_u_heat,
                ahu_u_cool,
                dt_min=float(STEP_MINUTES),
            )
        elif self._thermal_estimator is not None:
            self._record_prev_effort(continuous, discrete)
            if self.use_v23_bleed and self._pending_rls_obs is not None:
                t_min_k, t_max_k, t_mean_k, mean_oat_val = self._pending_rls_obs
                self._pending_rls_obs = None
                self._thermal_estimator.update(
                    t_min_k,
                    t_max_k,
                    t_mean_k,
                    mean_oat_val,
                    self._prev_u_heat,
                    self._prev_u_cool,
                    dt_min=float(STEP_MINUTES),
                )
        return {"continuous_action": continuous, "discrete_action": discrete}

    @staticmethod
    def _sanitize_lead_time(
        est: ThermalLeadTime | None,
        max_heat_lead_min: float = RLS_MAX_HEAT_LEAD_MIN,
        max_cool_lead_min: float = RLS_MAX_COOL_LEAD_MIN,
    ) -> ThermalLeadTime | None:
        """Validate and clamp ThermalLeadTime boundary outputs from external estimators."""
        if est is None or not est.is_ready:
            return ThermalLeadTime(0.0, "none", False, 0.0) if est is not None else None
        direction = est.direction if est.direction in ("heat", "cool", "none") else "none"
        lead = float(est.lead_time_min)
        if not math.isfinite(lead):
            return ThermalLeadTime(0.0, "none", False, 0.0)
        max_lead = (
            max_heat_lead_min
            if direction == "heat"
            else (max_cool_lead_min if direction == "cool" else max(max_heat_lead_min, max_cool_lead_min))
        )
        lead = min(max_lead, max(0.0, lead))
        tau = float(est.est_tau_min) if (est.est_tau_min is not None and math.isfinite(est.est_tau_min)) else 0.0
        if direction == "none" or lead <= 0.0:
            return ThermalLeadTime(0.0, "none", True, tau)
        return ThermalLeadTime(lead, direction, True, tau)

    def _rls_precond_band(
        self,
        rem_min: float | None,
        active_lead_min: float,
        direction: str,
        oat_ref: float | None,
        start_gap_k: float | None = None,
    ) -> tuple[float, float]:
        """Target-anchored 2-way morning pre-conditioning ramp matching RLS wake lead time."""
        c_lo, c_hi = self.comfort_temp_window
        rem = 0.0 if rem_min is None else float(rem_min)
        denom = max(float(active_lead_min), float(STEP_MINUTES))
        progress = min(1.0, max(0.0, 1.0 - rem / denom))
        if direction == "heat":
            ramp_span = 6.0 if start_gap_k is None else min(6.0, max(0.0, 0.5 * float(start_gap_k)))
            return c_lo - ramp_span * (1.0 - progress), 330.0
        if direction == "cool":
            if (
                oat_ref is not None
                and math.isfinite(oat_ref)
                and oat_ref > TOU_PRECOOL_OAT_THRESH_K
                and (self.use_v23_bleed or self.cfg.precool_tou_delta_k > 0.0)
            ):
                delta = (
                    max(self.cfg.margin_cool_k, self.cfg.precool_tou_delta_k)
                    if self.use_v23_bleed
                    else self.cfg.precool_tou_delta_k
                )
            else:
                delta = self.cfg.margin_cool_k
            return self.cfg.eco_frost_temp_k, c_hi - delta * progress
        return self.cfg.eco_frost_temp_k, 330.0

    def _compute_ahu_thermo_vectors(
        self,
        t_all: np.ndarray,
        all_finite_t: bool,
        ahu_oats: list[float | None],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Compute per-AHU [K] extrema, mean, and OAT, invalidating whole AHU rows on any sensor fault."""
        t_min = self._ahu_t_min_buf
        t_max = self._ahu_t_max_buf
        t_mean = self._ahu_t_mean_buf
        oat = self._ahu_oat_buf
        t_min.fill(np.nan)
        t_max.fill(np.nan)
        t_mean.fill(np.nan)
        oat.fill(np.nan)
        for i, oat_v in enumerate(ahu_oats):
            if oat_v is not None and math.isfinite(oat_v):
                oat[i] = oat_v
        if self._n_ne <= 0:
            return t_min, t_max, t_mean, oat, None, None, None
        starts = self._ahu_starts
        if all_finite_t:
            ne_min = np.minimum.reduceat(t_all, starts)
            ne_max = np.maximum.reduceat(t_all, starts)
            ne_mean = np.add.reduceat(t_all, starts) / self._ahu_n_zones_arr
            t_min[self._nonempty_ahu_arr] = ne_min
            t_max[self._nonempty_ahu_arr] = ne_max
            t_mean[self._nonempty_ahu_arr] = ne_mean
            return t_min, t_max, t_mean, oat, ne_min, ne_max, ne_mean
        ne_any_bad = np.maximum.reduceat((~np.isfinite(t_all)).view(np.uint8), starts) > 0
        for k in range(self._n_ne):
            if not ne_any_bad[k]:
                i = self._nonempty_ahu[k]
                s_idx, e_idx = self._ahu_slices[i]
                t_slice = t_all[s_idx:e_idx]
                t_min[i] = float(t_slice.min())
                t_max[i] = float(t_slice.max())
                t_mean[i] = float(t_slice.mean())
        return t_min, t_max, t_mean, oat, None, None, None

    def _compute_ahu_final_efforts(
        self, continuous: np.ndarray, discrete: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract [K] final clipped cooling and heating efforts per AHU after HWS emission."""
        u_cool = self._ahu_u_cool_buf
        u_heat = self._ahu_u_heat_buf
        u_cool.fill(0.0)
        u_heat.fill(0.0)
        if self.n_discrete > 0:
            run_on = self._ahu_has_run_disc & (discrete[self._ahu_run_disc_safe] > 0)
        else:
            run_on = np.zeros(self.n_ahu, dtype=bool)
        cool_mask = run_on & self._ahu_has_temp_cont
        if cool_mask.any():
            u_vals = continuous[self._ahu_temp_cont_safe]
            u_cool[cool_mask] = np.clip((0.15 - u_vals[cool_mask]) / 1.15, 0.0, 1.0)
        if (
            0 <= self.water_discrete_idx < self.n_discrete
            and discrete[self.water_discrete_idx] > 0
            and self._n_ne > 0
            and self.n_continuous > 0
        ):
            rh_vals = continuous[self._z_reheat_act_idx_full]
            rh_01 = np.where(self._z_has_reheat, np.clip(0.5 * (rh_vals + 1.0), 0.0, 1.0), 0.0)
            ne_rh_sum = np.add.reduceat(rh_01, self._ahu_starts)
            ne_rh_mean = np.where(
                self._ahu_n_reheat_arr > 0.0,
                ne_rh_sum / np.maximum(1.0, self._ahu_n_reheat_arr),
                0.0,
            )
            u_heat[self._nonempty_ahu_arr] = ne_rh_mean
            u_heat *= run_on
        return u_heat, u_cool

    def _record_prev_effort(self, continuous: np.ndarray, discrete: np.ndarray) -> None:
        """Record normalized scalar heating and cooling effort [0, 1] for next-step RLS update."""
        u_cool = 0.0
        n_ahu_run = len(self._ahu_run_disc_idx)
        if n_ahu_run > 0:
            on_mask = discrete[self._ahu_run_disc_idx] > 0
            if on_mask.any():
                u_vals = continuous[self._ahu_temp_cont_idx]
                active_cool = on_mask & (u_vals < 0.15)
                if active_cool.any():
                    eff = (0.15 - u_vals[active_cool]) / 1.15
                    eff = np.minimum(1.0, eff)
                    u_cool = float(eff.sum()) / float(n_ahu_run)

        u_heat = 0.0
        if (
            0 <= self.water_discrete_idx < self.n_discrete
            and discrete[self.water_discrete_idx] > 0
            and len(self._all_reheat_idx_arr) > 0
        ):
            rh = continuous[self._all_reheat_idx_arr]
            u_heat = float(np.clip(0.5 * (rh + 1.0), 0.0, 1.0).mean())
        self._prev_u_heat = u_heat
        self._prev_u_cool = u_cool

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        obs_arr = np.asarray(obs, dtype=np.float64)
        comfort_now, comfort_soon, num_occ, hour = self._read_schedule_signals(obs_arr)
        ne_min_cached: np.ndarray | None = None
        ne_max_cached: np.ndarray | None = None
        ne_mean_cached: np.ndarray | None = None
        mixed_per_ahu_precond = False
        ahu_precond_ne: np.ndarray | None = None
        ahu_rls_ready: np.ndarray | None = None
        ahu_lunch_relax_ne: np.ndarray | None = None
        ahu_t_min_arr: np.ndarray | None = None
        ahu_t_mean_arr: np.ndarray | None = None
        ahu_oat_arr: np.ndarray | None = None
        morning_holiday_block = False
        night_flush_ahu: np.ndarray | None = None
        ahu_flush_ne: np.ndarray | None = None
        force_cold_sat_ahu: np.ndarray | None = None
        bleed_tank_floor_k = V23_BLEED_TANK_FLOOR_K

        if not self.use_rls:
            mode = self.supervisor.update(comfort_now, comfort_soon, num_occ, hour=hour)
            if mode == SupervisoryMode.PRE_CONDITIONING:
                self.precond_steps = min(PRECOND_MAX_STEPS, self.precond_steps + 1)
            else:
                self.precond_steps = 0

            continuous = self._cont_template.copy()
            discrete = np.zeros(self.n_discrete, dtype=np.int32)

            if self._n_ne == 0:
                return self._emit_hws_command(continuous, discrete, 0.0, None)

            active_hold_mode = mode in (SupervisoryMode.OCCUPIED, SupervisoryMode.LUNCH_VACANCY)
            active_precond = mode == SupervisoryMode.PRE_CONDITIONING and self.precond_steps >= 6
            unocc_frost_mode = (
                mode in (SupervisoryMode.UNOCCUPIED_OFF, SupervisoryMode.HOLIDAY_RELEASE)
                or (mode == SupervisoryMode.PRE_CONDITIONING and self.precond_steps < 6)
            )
            is_coast = mode == SupervisoryMode.PRE_DEPARTURE_COAST

            # Update 24h trailing OAT EMA across finite AHU sensors (gates summer TOU pre-cool).
            ahu_oats: list[float | None] = [None] * self.n_ahu
            oat_sum = 0.0
            oat_cnt = 0
            for i, ctrl in enumerate(self.ahu_controllers):
                oat_v = self._read_ahu_oat(obs_arr, ctrl)
                ahu_oats[i] = oat_v
                if oat_v is not None:
                    oat_sum += oat_v
                    oat_cnt += 1
            mean_oat_val: float | None = None
            if oat_cnt > 0:
                mean_oat = oat_sum / oat_cnt
                mean_oat_val = mean_oat
                self._oat_ema = (
                    mean_oat
                    if self._oat_ema is None
                    else (1.0 - OAT_EMA_ALPHA) * self._oat_ema + OAT_EMA_ALPHA * mean_oat
                )

            t_all = obs_arr[self._z_temp_idx] * self.zone_temp_std + self.zone_temp_mean
            if not np.isfinite(t_all).all():
                return self._get_action_sparse_fallback(
                    obs_arr, t_all, ahu_oats, mode, active_hold_mode, active_precond, unocc_frost_mode, is_coast, continuous, discrete
                )
            rls_morning_active = False
            rls_rem_min: float | None = None
            sched = None
            weekend_deep_setback = False
            tank_bleed_active = False
            hws_tank_temp_k: float | None = None
        else:
            hod_sin = float(obs_arr[self.hod_sin_index]) if self.hod_sin_index is not None else None
            hod_cos = float(obs_arr[self.hod_cos_index]) if self.hod_cos_index is not None else None
            dow_sin = float(obs_arr[self.dow_sin_index]) if self.dow_sin_index is not None else None
            dow_cos = float(obs_arr[self.dow_cos_index]) if self.dow_cos_index is not None else None
            sched = self.clock.update(
                comfort_now, comfort_soon, hod_sin, hod_cos, dow_sin, dow_cos, fallback_hour=hour
            )
            cur_hour = sched.local_hour

            ahu_oats = [None] * self.n_ahu
            oat_sum = 0.0
            oat_cnt = 0
            for i, ctrl in enumerate(self.ahu_controllers):
                oat_v = self._read_ahu_oat(obs_arr, ctrl)
                ahu_oats[i] = oat_v
                if oat_v is not None:
                    oat_sum += oat_v
                    oat_cnt += 1
            mean_oat_val: float | None = None
            if oat_cnt > 0:
                mean_oat_val = oat_sum / oat_cnt
                self._oat_ema = (
                    mean_oat_val
                    if self._oat_ema is None
                    else (1.0 - OAT_EMA_ALPHA) * self._oat_ema + OAT_EMA_ALPHA * mean_oat_val
                )

            if self._n_zones > 0:
                t_all = obs_arr[self._z_temp_idx] * self.zone_temp_std + self.zone_temp_mean
                t_min_k = float(t_all.min())
                t_max_k = float(t_all.max())
                t_mean_k = float(t_all.mean())
                all_finite_t = math.isfinite(t_min_k) and math.isfinite(t_max_k) and math.isfinite(t_mean_k)
                if not all_finite_t:
                    valid_t = t_all[np.isfinite(t_all)]
                    if len(valid_t) > 0:
                        t_min_k = float(valid_t.min())
                        t_max_k = float(valid_t.max())
                        t_mean_k = float(valid_t.mean())
            else:
                t_all = np.empty(0, dtype=np.float64)
                all_finite_t = True
                t_min_k = t_max_k = t_mean_k = float("nan")

            c_lo_win, c_hi_win = self.comfort_temp_window
            lead_time_active = False
            rls_morning_active = False
            rls_rem_min = sched.minutes_to_open
            lunch_recovery_active = False
            lunch_guard_min_override: float | None = None
            in_lunch_window = False

            if self._thermal_bank is not None:
                ahu_t_min, ahu_t_max, ahu_t_mean, ahu_oat, ne_min_cached, ne_max_cached, ne_mean_cached = (
                    self._compute_ahu_thermo_vectors(t_all, all_finite_t, ahu_oats)
                )
                ahu_t_min_arr, ahu_t_mean_arr, ahu_oat_arr = ahu_t_min, ahu_t_mean, ahu_oat
                if (
                    self.use_v33_physics
                    and self._economic_planner is not None
                    and hasattr(self._economic_planner, "observe_thermal_state")
                ):
                    self._economic_planner.observe_thermal_state(ahu_t_mean, dt_min=float(STEP_MINUTES))
                self._pending_bank_obs = (ahu_t_min, ahu_t_max, ahu_t_mean, ahu_oat)
                ahu_sensor_valid = np.isfinite(ahu_t_min) & np.isfinite(ahu_t_max) & np.isfinite(ahu_oat)
                any_bank_valid = bool(ahu_sensor_valid.any())
                ahu_rls_ready = np.zeros(self.n_ahu, dtype=bool)
                ahu_rls_wake = np.zeros(self.n_ahu, dtype=bool)

                morning_horizon_min = max(V31_PER_AHU_MAX_HEAT_LEAD_MIN, V31_PER_AHU_MAX_COOL_LEAD_MIN)
                in_morning_window = (
                    (not comfort_now)
                    and sched.is_calibrated
                    and sched.minutes_to_open is not None
                    and 0.0 < sched.minutes_to_open <= morning_horizon_min
                )
                if in_morning_window:
                    holiday_block = (
                        self.idx_comfort_soon is not None
                        and sched.minutes_to_open <= 60.0
                        and (not comfort_soon)
                    )
                    morning_holiday_block = holiday_block
                    if holiday_block or not any_bank_valid:
                        self._cached_ahu_morning_leads = None
                        self._cached_ahu_valid_mask = None
                        self._rls_eval_counter = 0
                        self._ahu_morning_latched.fill(False)
                        self._ahu_morning_lead_min.fill(0.0)
                        self._ahu_morning_start_gap.fill(0.0)
                        self._ahu_morning_dir = ["none"] * self.n_ahu
                    else:
                        if (
                            self._cached_ahu_morning_leads is None
                            or self._cached_ahu_valid_mask is None
                            or (not np.array_equal(self._cached_ahu_valid_mask, ahu_sensor_valid))
                            or (self._rls_eval_counter % RLS_ROLLOUT_INTERVAL_STEPS) == 0
                        ):
                            target_lo = c_lo_win
                            if (
                                self._oat_ema is not None
                                and self._oat_ema > TOU_PRECOOL_OAT_THRESH_K
                                and (self.use_v23_bleed or self.cfg.precool_tou_delta_k > 0.0)
                            ):
                                delta_cool = (
                                    max(self.cfg.margin_cool_k, self.cfg.precool_tou_delta_k)
                                    if self.use_v23_bleed
                                    else self.cfg.precool_tou_delta_k
                                )
                                target_hi = c_hi_win - delta_cool
                            else:
                                target_hi = c_hi_win - self.cfg.margin_cool_k
                            raw_leads = self._thermal_bank.predict_ahu_leads(
                                ahu_t_min,
                                ahu_t_max,
                                ahu_oat,
                                target_lo,
                                target_hi,
                                self.cfg.ramp_safety_factor,
                            )
                            sanitized_leads = [
                                self._sanitize_lead_time(
                                    est_i,
                                    max_heat_lead_min=V31_PER_AHU_MAX_HEAT_LEAD_MIN,
                                    max_cool_lead_min=V31_PER_AHU_MAX_COOL_LEAD_MIN,
                                )
                                for est_i in raw_leads
                            ]
                            if (
                                self.use_v33_physics
                                and self._economic_planner is not None
                                and hasattr(self._economic_planner, "adjust_precond_leads")
                            ):
                                sanitized_leads = self._economic_planner.adjust_precond_leads(
                                    sanitized_leads,
                                    ahu_t_min,
                                    ahu_t_max,
                                    ahu_oat,
                                    c_lo_win,
                                    c_hi_win,
                                    max_heat_lead_min=V31_PER_AHU_MAX_HEAT_LEAD_MIN,
                                )
                            self._cached_ahu_morning_leads = sanitized_leads
                            self._cached_ahu_valid_mask = ahu_sensor_valid.copy()
                        self._rls_eval_counter += 1

                        cached_leads = self._cached_ahu_morning_leads
                        for i in range(self.n_ahu):
                            est_i = cached_leads[i]
                            if est_i is not None and est_i.is_ready and ahu_sensor_valid[i]:
                                ahu_rls_ready[i] = True
                                if self._ahu_morning_latched[i]:
                                    ahu_rls_wake[i] = True
                                    if est_i.direction == "heat":
                                        self._ahu_morning_lead_min[i] = max(
                                            self._ahu_morning_lead_min[i], est_i.lead_time_min
                                        )
                                elif (
                                    est_i.direction in ("heat", "cool")
                                    and sched.minutes_to_open <= est_i.lead_time_min
                                ):
                                    ahu_rls_wake[i] = True
                                    is_heat = est_i.direction == "heat"
                                    self._ahu_morning_latched[i] = is_heat
                                    self._ahu_morning_lead_min[i] = est_i.lead_time_min
                                    self._ahu_morning_dir[i] = est_i.direction
                                    self._ahu_morning_start_gap[i] = (
                                        max(0.0, c_lo_win - float(ahu_t_min[i])) if is_heat else 0.0
                                    )
                                else:
                                    self._ahu_morning_lead_min[i] = 0.0
                                    self._ahu_morning_start_gap[i] = 0.0
                                    self._ahu_morning_dir[i] = "none"
                            else:
                                self._ahu_morning_latched[i] = False
                                self._ahu_morning_lead_min[i] = 0.0
                                self._ahu_morning_start_gap[i] = 0.0
                                self._ahu_morning_dir[i] = "none"
                        lead_time_active = bool(ahu_rls_wake.any())
                else:
                    self._rls_eval_counter = 0
                    self._cached_ahu_morning_leads = None
                    self._cached_ahu_valid_mask = None
                    self._ahu_morning_latched.fill(False)
                    self._ahu_morning_lead_min.fill(0.0)
                    self._ahu_morning_start_gap.fill(0.0)
                    self._ahu_morning_dir = ["none"] * self.n_ahu

                ahu_lunch_ready = np.zeros(self.n_ahu, dtype=bool)
                ahu_lunch_recover = np.zeros(self.n_ahu, dtype=bool)
                in_lunch_window = (
                    comfort_now
                    and self.supervisor.seen_occupant_today
                    and (cur_hour is not None and 11 <= cur_hour <= 13)
                    and any_bank_valid
                    and (self.supervisor._is_occupied(num_occ, comfort_now=comfort_now) is False)
                )
                if in_lunch_window:
                    if (
                        self._cached_ahu_lunch_leads is None
                        or self._cached_ahu_lunch_valid_mask is None
                        or (not np.array_equal(self._cached_ahu_lunch_valid_mask, ahu_sensor_valid))
                        or (self._rls_lunch_eval_counter % RLS_ROLLOUT_INTERVAL_STEPS) == 0
                    ):
                        raw_lunch_list = self._thermal_bank.predict_ahu_leads(
                            ahu_t_min,
                            ahu_t_max,
                            ahu_oat,
                            c_lo_win,
                            c_hi_win,
                            self.cfg.ramp_safety_factor,
                        )
                        self._cached_ahu_lunch_leads = [
                            self._sanitize_lead_time(est_i) for est_i in raw_lunch_list
                        ]
                        self._cached_ahu_lunch_valid_mask = ahu_sensor_valid.copy()
                    self._rls_lunch_eval_counter += 1

                    rem_lunch = (
                        sched.minutes_to_lunch_end
                        if sched.minutes_to_lunch_end is not None
                        else max(0.0, 60.0 - (self.supervisor.vacancy_steps + 1) * STEP_MINUTES)
                    )
                    max_ready_lunch_lead = 0.0
                    for i, l_est in enumerate(self._cached_ahu_lunch_leads):
                        if l_est is not None and l_est.is_ready and ahu_sensor_valid[i]:
                            ahu_lunch_ready[i] = True
                            l_lead = (
                                0.0
                                if l_est.direction == "none"
                                else min(
                                    RLS_LUNCH_MAX_LEAD_MIN,
                                    max(RLS_LUNCH_MIN_LEAD_MIN, l_est.lead_time_min),
                                )
                            )
                            max_ready_lunch_lead = max(max_ready_lunch_lead, l_lead)
                            if l_lead > 0.0 and rem_lunch <= l_lead:
                                ahu_lunch_recover[i] = True
                    lunch_recovery_active = bool(ahu_lunch_recover.any())
                    if (not lunch_recovery_active) and ahu_lunch_ready.any():
                        lunch_guard_min_override = max(0.0, 60.0 - max_ready_lunch_lead)
                else:
                    self._rls_lunch_eval_counter = 0
                    self._cached_ahu_lunch_leads = None
                    self._cached_ahu_lunch_valid_mask = None
            else:
                has_valid_thermo = (
                    self._thermal_estimator is not None
                    and mean_oat_val is not None
                    and math.isfinite(mean_oat_val)
                    and math.isfinite(t_min_k)
                    and math.isfinite(t_max_k)
                )
                self._pending_rls_obs = None
                if has_valid_thermo:
                    if self.use_v23_bleed:
                        self._pending_rls_obs = (
                            t_min_k,
                            t_max_k,
                            t_mean_k,
                            mean_oat_val,
                        )
                    else:
                        self._thermal_estimator.update(
                            t_min_k,
                            t_max_k,
                            t_mean_k,
                            mean_oat_val,
                            self._prev_u_heat,
                            self._prev_u_cool,
                            dt_min=float(STEP_MINUTES),
                        )

                in_morning_window = (
                    (not comfort_now)
                    and sched.is_calibrated
                    and sched.minutes_to_open is not None
                    and 0.0 < sched.minutes_to_open <= RLS_MAX_LEAD_TIME_MIN
                    and has_valid_thermo
                )
                if in_morning_window:
                    holiday_block = (
                        self.idx_comfort_soon is not None
                        and sched.minutes_to_open <= 60.0
                        and (not comfort_soon)
                    )
                    if holiday_block:
                        self._cached_morning_lead = None
                        self._rls_eval_counter = 0
                    else:
                        if (
                            self._cached_morning_lead is None
                            or (self._rls_eval_counter % RLS_ROLLOUT_INTERVAL_STEPS) == 0
                        ):
                            target_lo = c_lo_win
                            if (
                                self._oat_ema is not None
                                and self._oat_ema > TOU_PRECOOL_OAT_THRESH_K
                                and (self.use_v23_bleed or self.cfg.precool_tou_delta_k > 0.0)
                            ):
                                delta_cool = (
                                    max(self.cfg.margin_cool_k, self.cfg.precool_tou_delta_k)
                                    if self.use_v23_bleed
                                    else self.cfg.precool_tou_delta_k
                                )
                                target_hi = c_hi_win - delta_cool
                            else:
                                target_hi = c_hi_win - self.cfg.margin_cool_k
                            raw_est = self._thermal_estimator.predict_lead_time(
                                t_min_k,
                                t_max_k,
                                mean_oat_val,
                                target_lo,
                                target_hi,
                                self.cfg.ramp_safety_factor,
                            )
                            self._cached_morning_lead = self._sanitize_lead_time(raw_est)
                        self._rls_eval_counter += 1

                        est = self._cached_morning_lead
                        if est is not None and est.is_ready:
                            rls_morning_active = True
                            if est.direction in ("heat", "cool") and sched.minutes_to_open <= est.lead_time_min:
                                lead_time_active = True
                                self._active_lead_time_min = max(self._active_lead_time_min, est.lead_time_min)
                                self._active_lead_dir = est.direction
                else:
                    self._rls_eval_counter = 0
                    self._cached_morning_lead = None
                    self._active_lead_time_min = 0.0
                    self._active_lead_dir = "none"

                in_lunch_window = (
                    comfort_now
                    and self.supervisor.seen_occupant_today
                    and (cur_hour is not None and 11 <= cur_hour <= 13)
                    and has_valid_thermo
                    and (self.supervisor._is_occupied(num_occ, comfort_now=comfort_now) is False)
                )
                if in_lunch_window:
                    if (
                        self._cached_lunch_lead is None
                        or (self._rls_lunch_eval_counter % RLS_ROLLOUT_INTERVAL_STEPS) == 0
                    ):
                        raw_lunch = self._thermal_estimator.predict_lead_time(
                            t_min_k,
                            t_max_k,
                            mean_oat_val,
                            c_lo_win,
                            c_hi_win,
                            self.cfg.ramp_safety_factor,
                        )
                        self._cached_lunch_lead = self._sanitize_lead_time(raw_lunch)
                    self._rls_lunch_eval_counter += 1

                    lunch_est = self._cached_lunch_lead
                    if lunch_est is not None and lunch_est.is_ready:
                        lunch_lead = (
                            0.0
                            if lunch_est.direction == "none"
                            else min(RLS_LUNCH_MAX_LEAD_MIN, max(RLS_LUNCH_MIN_LEAD_MIN, lunch_est.lead_time_min))
                        )
                        rem_lunch = (
                            sched.minutes_to_lunch_end
                            if sched.minutes_to_lunch_end is not None
                            else max(0.0, 60.0 - (self.supervisor.vacancy_steps + 1) * STEP_MINUTES)
                        )
                        if lunch_lead > 0.0 and rem_lunch <= lunch_lead:
                            lunch_recovery_active = True
                        else:
                            lunch_guard_min_override = max(0.0, 60.0 - lunch_lead)
                else:
                    self._rls_lunch_eval_counter = 0
                    self._cached_lunch_lead = None

            holiday_grace_override = (
                15.0
                if self._n_zones >= 30
                else (20.0 if self._n_zones >= 15 else float(self.cfg.holiday_grace_min))
            ) if self.use_v33_physics else None
            mode = self.supervisor.update(
                comfort_now,
                comfort_soon,
                num_occ,
                lead_time_active=lead_time_active,
                hour=cur_hour,
                lunch_recovery_active=lunch_recovery_active,
                lunch_guard_min_override=lunch_guard_min_override,
                holiday_grace_min_override=holiday_grace_override,
            )
            if mode == SupervisoryMode.PRE_CONDITIONING:
                self.precond_steps = min(PRECOND_MAX_STEPS, self.precond_steps + 1)
            else:
                self.precond_steps = 0

            continuous = self._cont_template.copy()
            discrete = np.zeros(self.n_discrete, dtype=np.int32)

            if self._n_ne == 0:
                return self._emit_hws_command(continuous, discrete, 0.0, None)

            active_hold_mode = mode in (SupervisoryMode.OCCUPIED, SupervisoryMode.LUNCH_VACANCY)
            if self._thermal_bank is not None:
                if mode == SupervisoryMode.PRE_CONDITIONING:
                    ahu_precond_ne = np.array(
                        [
                            bool(ahu_rls_wake[self._nonempty_ahu[k]])
                            if ahu_rls_ready[self._nonempty_ahu[k]]
                            else (self.precond_steps >= 6)
                            for k in range(self._n_ne)
                        ],
                        dtype=bool,
                    )
                    mixed_per_ahu_precond = bool(ahu_precond_ne.any())
                    active_precond = mixed_per_ahu_precond
                    unocc_frost_mode = not mixed_per_ahu_precond
                else:
                    active_precond = False
                    unocc_frost_mode = mode in (
                        SupervisoryMode.UNOCCUPIED_OFF,
                        SupervisoryMode.HOLIDAY_RELEASE,
                    )
                if in_lunch_window and mode == SupervisoryMode.OCCUPIED and lunch_recovery_active:
                    relax_mask = ahu_lunch_ready & (~ahu_lunch_recover)
                    if relax_mask.any():
                        ahu_lunch_relax_ne = relax_mask[self._nonempty_ahu_arr]
            elif rls_morning_active:
                active_precond = (mode == SupervisoryMode.PRE_CONDITIONING) and lead_time_active
                unocc_frost_mode = (
                    mode in (SupervisoryMode.UNOCCUPIED_OFF, SupervisoryMode.HOLIDAY_RELEASE)
                    or (mode == SupervisoryMode.PRE_CONDITIONING and (not lead_time_active))
                )
            else:
                active_precond = mode == SupervisoryMode.PRE_CONDITIONING and self.precond_steps >= 6
                unocc_frost_mode = (
                    mode in (SupervisoryMode.UNOCCUPIED_OFF, SupervisoryMode.HOLIDAY_RELEASE)
                    or (mode == SupervisoryMode.PRE_CONDITIONING and self.precond_steps < 6)
                )
            is_coast = mode == SupervisoryMode.PRE_DEPARTURE_COAST
            weekend_deep_setback = bool(
                self.use_v23_bleed
                and sched is not None
                and sched.is_calibrated
                and sched.minutes_to_open is not None
                and sched.minutes_to_open > V23_WEEKEND_DEEP_SETBACK_MIN
            )
            remaining_min = (
                (self.supervisor.workday_steps - self.supervisor.steps_in_comfort) * STEP_MINUTES
                if comfort_now
                else -1
            )
            tank_bleed_active = bool(
                self.use_v23_bleed
                and comfort_now
                and self.supervisor.seen_occupant_today
                and 0 <= remaining_min <= V23_BLEED_WINDOW_MIN
            )
            hws_tank_temp_k: float | None = None
            if tank_bleed_active and self.hws_temp_sensor_idx is not None:
                raw_tw = float(obs_arr[self.hws_temp_sensor_idx])
                if math.isfinite(raw_tw) and 280.0 <= raw_tw <= 380.0:
                    hws_tank_temp_k = raw_tw

            if (
                all_finite_t
                and self.use_v33_physics
                and (unocc_frost_mode or mixed_per_ahu_precond)
                and self._economic_planner is not None
                and hasattr(self._economic_planner, "compute_night_flush")
            ):
                if ahu_t_min_arr is None or ahu_t_mean_arr is None or ahu_oat_arr is None:
                    ahu_t_min_arr, _, ahu_t_mean_arr, ahu_oat_arr, ne_min_cached, ne_max_cached, ne_mean_cached = (
                        self._compute_ahu_thermo_vectors(t_all, all_finite_t, ahu_oats)
                    )
                morning_holiday_block = bool(
                    morning_holiday_block
                    or (
                        self.idx_comfort_soon is not None
                        and sched is not None
                        and sched.is_calibrated
                        and sched.minutes_to_open is not None
                        and 0.0 < sched.minutes_to_open <= 60.0
                        and (not comfort_soon)
                    )
                )
                night_flush_ahu = self._economic_planner.compute_night_flush(
                    sched,
                    ahu_t_min_arr,
                    ahu_t_mean_arr,
                    ahu_oat_arr,
                    c_lo_win,
                    self._oat_ema,
                    holiday_block=morning_holiday_block,
                )

            if hws_tank_temp_k is None and self.use_v33_physics and self.hws_temp_sensor_idx is not None:
                raw_tw = float(obs_arr[self.hws_temp_sensor_idx])
                if math.isfinite(raw_tw) and 280.0 <= raw_tw <= 380.0:
                    hws_tank_temp_k = raw_tw

            if not all_finite_t:
                return self._get_action_sparse_fallback(
                    obs_arr,
                    t_all,
                    ahu_oats,
                    mode,
                    active_hold_mode,
                    active_precond,
                    unocc_frost_mode,
                    is_coast,
                    continuous,
                    discrete,
                    weekend_deep_setback=weekend_deep_setback,
                )

        starts = self._ahu_starts
        n_z_arr = self._ahu_n_zones_arr
        n_ne = self._n_ne

        if not active_hold_mode:
            for k in range(n_ne):
                self.ahu_coasting[self._nonempty_ahu[k]] = False

        ahu_asleep_ne: np.ndarray | None = None
        ahu_frost_ne: np.ndarray | None = None
        ahu_heat_p_cap_norm = np.full(n_ne, HEAT_PRESSURE_CAP_NORM, dtype=np.float64)
        ahu_eff_margin_cool_ne: np.ndarray | None = None
        ahu_eff_margin_heat_ne: np.ndarray | None = None

        # Fast path when all AHUs are in unoccupied frost monitoring mode.
        if unocc_frost_mode:
            z_min_ahu = ne_min_cached if ne_min_cached is not None else np.minimum.reduceat(t_all, starts)
            lo_eff_ne = np.empty(n_ne, dtype=np.float64)
            any_frost = False
            any_flush = False
            flush_ne = np.zeros(n_ne, dtype=bool)
            weekend_floor = max(
                V23_WEEKEND_DEEP_SETBACK_FLOOR_MIN_K,
                self.cfg.eco_frost_temp_k - V23_WEEKEND_DEEP_SETBACK_DROP_K,
            )
            c_lo_flush = self.comfort_temp_window[0]
            for k in range(n_ne):
                i = self._nonempty_ahu[k]
                ctrl = self.ahu_controllers[i]
                frost_floor = (
                    weekend_floor if weekend_deep_setback else self._frost_floor_from_oat(ahu_oats[i])
                )
                z_min_i = float(z_min_ahu[k])
                if self.ahu_frost_active[i]:
                    if (
                        self.ahu_state_steps[i] >= MIN_ON_STEPS
                        and z_min_i >= frost_floor + FROST_HYSTERESIS_K
                    ):
                        self.ahu_frost_active[i] = False
                else:
                    if z_min_i < frost_floor - FROST_EMERGENCY_DROP_K or (
                        z_min_i < frost_floor and self.ahu_state_steps[i] >= MIN_FROST_OFF_STEPS
                    ):
                        self.ahu_frost_active[i] = True
                if not self.ahu_frost_active[i]:
                    s_idx, e_idx = self._ahu_slices[i]
                    self._zone_cool_int[s_idx:e_idx] = 0.0
                    self._zone_heat_int[s_idx:e_idx] = 0.0
                    if night_flush_ahu is not None and bool(night_flush_ahu[i]):
                        any_flush = True
                        flush_ne[k] = True
                        lo_eff_ne[k] = frost_floor
                    else:
                        self._shut_ahu_off(i, discrete, ctrl, clear_cool_int=True)
                else:
                    any_frost = True
                    lo_eff_ne[k] = frost_floor + FROST_HYSTERESIS_K
            if any_flush and not any_frost:
                for k in range(n_ne):
                    if flush_ne[k]:
                        i = self._nonempty_ahu[k]
                        ctrl = self.ahu_controllers[i]
                        self.ahu_pressure_norm[i] = -1.0
                        self.ahu_cool_integral[i] = 0.0
                        self.ahu_t_sup[i] = None
                        continuous[ctrl["temp_idx"]] = 1.0
                        if ctrl["pressure_idx"] is not None:
                            continuous[ctrl["pressure_idx"]] = -1.0
                        if ctrl["recirc_idx"] is not None:
                            continuous[ctrl["recirc_idx"]] = -1.0
                        self._set_ahu_run(i, True, discrete, ctrl)
                d_flush = np.clip((t_all - (c_lo_flush + 1.0)) / 3.0, 0.0, 1.0)
                d_flush = np.where(flush_ne[self._zone_ahu_idx], d_flush, 0.0)
                damper_norms_f = 2.0 * d_flush - 1.0
                if self._all_have_damper:
                    continuous[self._z_damper_act_idx] = damper_norms_f
                elif len(self._z_damper_act_idx) > 0:
                    continuous[self._z_damper_act_idx] = damper_norms_f[self._z_has_damper]
                return self._emit_hws_command(continuous, discrete, 0.0, None)
            if not any_frost:
                return self._emit_hws_command(continuous, discrete, 0.0, None)
            ahu_flush_ne = flush_ne if any_flush else None
            lo_eff_all = lo_eff_ne[self._zone_ahu_idx]
            hi_eff_all = np.full(self._n_zones, 330.0, dtype=np.float64)
            s_lo_all, s_hi_all = lo_eff_all, hi_eff_all
        else:
            if mixed_per_ahu_precond and ahu_precond_ne is not None and ahu_rls_ready is not None:
                z_min_ahu = ne_min_cached if ne_min_cached is not None else np.minimum.reduceat(t_all, starts)
                lo_eff_ne = np.empty(n_ne, dtype=np.float64)
                hi_eff_ne = np.empty(n_ne, dtype=np.float64)
                ahu_asleep_ne = np.zeros(n_ne, dtype=bool)
                ahu_frost_ne = np.zeros(n_ne, dtype=bool)
                weekend_floor = max(
                    V23_WEEKEND_DEEP_SETBACK_FLOOR_MIN_K,
                    self.cfg.eco_frost_temp_k - V23_WEEKEND_DEEP_SETBACK_DROP_K,
                )
                for k in range(n_ne):
                    i = self._nonempty_ahu[k]
                    ctrl = self.ahu_controllers[i]
                    if ahu_precond_ne[k]:
                        self.ahu_frost_active[i] = False
                        if ahu_rls_ready[i]:
                            p_lo_i, p_hi_i = self._rls_precond_band(
                                rls_rem_min,
                                float(self._ahu_morning_lead_min[i]),
                                self._ahu_morning_dir[i],
                                self._oat_ema,
                                start_gap_k=float(self._ahu_morning_start_gap[i])
                                if self._ahu_morning_dir[i] == "heat"
                                else None,
                            )
                        else:
                            p_lo_i, p_hi_i = self._precond_band(self._oat_ema)
                        lo_eff_ne[k] = p_lo_i
                        hi_eff_ne[k] = p_hi_i
                    else:
                        ahu_frost_ne[k] = True
                        frost_floor = (
                            weekend_floor
                            if weekend_deep_setback
                            else self._frost_floor_from_oat(ahu_oats[i])
                        )
                        z_min_i = float(z_min_ahu[k])
                        if self.ahu_frost_active[i]:
                            if (
                                self.ahu_state_steps[i] >= MIN_ON_STEPS
                                and z_min_i >= frost_floor + FROST_HYSTERESIS_K
                            ):
                                self.ahu_frost_active[i] = False
                        else:
                            if z_min_i < frost_floor - FROST_EMERGENCY_DROP_K or (
                                z_min_i < frost_floor and self.ahu_state_steps[i] >= MIN_FROST_OFF_STEPS
                            ):
                                self.ahu_frost_active[i] = True
                        if not self.ahu_frost_active[i]:
                            s_idx, e_idx = self._ahu_slices[i]
                            self._zone_cool_int[s_idx:e_idx] = 0.0
                            self._zone_heat_int[s_idx:e_idx] = 0.0
                            if night_flush_ahu is not None and bool(night_flush_ahu[i]):
                                if ahu_flush_ne is None:
                                    ahu_flush_ne = np.zeros(n_ne, dtype=bool)
                                ahu_flush_ne[k] = True
                            else:
                                self._shut_ahu_off(i, discrete, ctrl, clear_cool_int=True)
                                ahu_asleep_ne[k] = True
                            lo_eff_ne[k] = frost_floor
                            hi_eff_ne[k] = 330.0
                        else:
                            lo_eff_ne[k] = frost_floor + FROST_HYSTERESIS_K
                            hi_eff_ne[k] = 330.0
                lo_eff_all = lo_eff_ne[self._zone_ahu_idx]
                hi_eff_all = hi_eff_ne[self._zone_ahu_idx]
                s_lo_all, s_hi_all = lo_eff_all, hi_eff_all
            else:
                for i in self._nonempty_ahu:
                    self.ahu_frost_active[i] = False
                if active_precond:
                    if rls_morning_active:
                        p_lo, p_hi = self._rls_precond_band(
                            rls_rem_min, self._active_lead_time_min, self._active_lead_dir, self._oat_ema
                        )
                    else:
                        p_lo, p_hi = self._precond_band(self._oat_ema)
                    lo_eff_all = np.full(self._n_zones, p_lo, dtype=np.float64)
                    hi_eff_all = np.full(self._n_zones, p_hi, dtype=np.float64)
                    s_lo_all, s_hi_all = lo_eff_all, hi_eff_all
                else:
                    s_lo_all, s_hi_all, lo_eff_all, hi_eff_all = self._compute_all_zone_bands(obs_arr, mode)
                    if ahu_lunch_relax_ne is not None and ahu_lunch_relax_ne.any():
                        s_lo_l, s_hi_l, lo_eff_l, hi_eff_l = self._compute_all_zone_bands(
                            obs_arr, SupervisoryMode.LUNCH_VACANCY
                        )
                        relax_z = ahu_lunch_relax_ne[self._zone_ahu_idx]
                        s_lo_all = np.where(relax_z, s_lo_l, s_lo_all)
                        s_hi_all = np.where(relax_z, s_hi_l, s_hi_all)
                        lo_eff_all = np.where(relax_z, lo_eff_l, lo_eff_all)
                        hi_eff_all = np.where(relax_z, hi_eff_l, hi_eff_all)

                    if (
                        self.use_economic_mpc
                        and self._economic_planner is not None
                        and mode == SupervisoryMode.OCCUPIED
                    ):
                        s_lo_raw_err = np.maximum(0.0, s_lo_all - t_all)
                        ahu_max_h_raw_ne = np.maximum.reduceat(s_lo_raw_err, starts)
                        ahu_h_frac_raw_ne = np.add.reduceat((s_lo_raw_err > 0.0).astype(np.float64), starts) / n_z_arr
                        ahu_max_h_full = np.zeros(self.n_ahu, dtype=np.float64)
                        ahu_h_frac_full = np.zeros(self.n_ahu, dtype=np.float64)
                        ahu_max_h_full[self._nonempty_ahu_arr] = ahu_max_h_raw_ne
                        ahu_h_frac_full[self._nonempty_ahu_arr] = ahu_h_frac_raw_ne
                        occ_state = (
                            self.supervisor._is_occupied(num_occ, comfort_now=comfort_now)
                            if self.use_rls
                            else (num_occ > 1e-3 if num_occ is not None else None)
                        )
                        rem_occ_min = float(
                            (self.supervisor.workday_steps - self.supervisor.steps_in_comfort) * STEP_MINUTES
                            if comfort_now
                            else -1
                        )
                        max_h_glob_raw = float(ahu_max_h_raw_ne.max()) if n_ne > 0 else 0.0
                        econ_kwargs: dict[str, Any] = {
                            "zone_ahu_idx": self._zone_ahu_idx,
                            "nonempty_ahu": self._nonempty_ahu_arr,
                            "n_ahu": self.n_ahu,
                            "base_lo_eff": lo_eff_all,
                            "base_hi_eff": hi_eff_all,
                            "z_boost": self._z_boost,
                            "ahu_max_heat_err": ahu_max_h_full,
                            "ahu_heat_zone_frac": ahu_h_frac_full,
                            "remaining_min": rem_occ_min,
                            "comfort_now": comfort_now,
                            "seen_occupant_today": self.supervisor.seen_occupant_today,
                            "max_heat_global": max_h_glob_raw,
                            "oat_ema": self._oat_ema,
                            "morning_start_hour": self.morning_start_hour,
                        }
                        if self.use_v33_physics:
                            econ_kwargs["z_ext_exposure"] = self._z_ext_exposure
                            econ_kwargs["ahu_t_mean"] = ahu_t_mean_arr
                            econ_kwargs["hws_tank_temp_k"] = hws_tank_temp_k
                        econ_targets = self._economic_planner.compute_targets(
                            sched,
                            t_all,
                            s_lo_all,
                            s_hi_all,
                            ahu_oat_arr if (self.use_v33_physics and ahu_oat_arr is not None) else ahu_oats,
                            occ_state,
                            self._thermal_bank,
                            **econ_kwargs,
                        )
                        econ_lo = np.asarray(econ_targets.lo_eff, dtype=np.float64)
                        econ_hi = np.asarray(econ_targets.hi_eff, dtype=np.float64)
                        if (
                            econ_lo.shape == (self._n_zones,)
                            and econ_hi.shape == (self._n_zones,)
                            and np.isfinite(econ_lo).all()
                            and np.isfinite(econ_hi).all()
                        ):
                            econ_lo = np.clip(econ_lo, s_lo_all - 0.15, s_lo_all + 0.80)
                            econ_hi = np.clip(econ_hi, s_hi_all - 1.20, s_hi_all + 0.15)
                            bad_band = econ_lo >= (econ_hi - 0.10)
                            if np.any(bad_band):
                                mid_e = 0.5 * (s_lo_all + s_hi_all)
                                econ_lo = np.where(bad_band, mid_e - 0.05, econ_lo)
                                econ_hi = np.where(bad_band, mid_e + 0.05, econ_hi)
                            if ahu_lunch_relax_ne is not None and ahu_lunch_relax_ne.any():
                                relax_z = ahu_lunch_relax_ne[self._zone_ahu_idx]
                                lo_eff_all = np.where(relax_z, lo_eff_all, econ_lo)
                                hi_eff_all = np.where(relax_z, hi_eff_all, econ_hi)
                            else:
                                lo_eff_all = econ_lo
                                hi_eff_all = econ_hi
                            ahu_eff_margin_heat_ne = np.minimum.reduceat(
                                np.maximum(0.0, lo_eff_all - s_lo_all), starts
                            )
                            ahu_eff_margin_cool_ne = np.minimum.reduceat(
                                np.maximum(0.0, s_hi_all - hi_eff_all), starts
                            )
                        econ_pa = np.asarray(econ_targets.max_heat_pa, dtype=np.float64)
                        if econ_pa.shape == (self.n_ahu,) and np.isfinite(econ_pa).all():
                            clamped_pa = np.clip(
                                econ_pa[self._nonempty_ahu_arr],
                                MIN_STATIC_PRESSURE_PA,
                                STATIC_PRESSURE_MAX_PA,
                            )
                            ahu_heat_p_cap_norm = 2.0 * (clamped_pa / STATIC_PRESSURE_MAX_PA) - 1.0
                        if self.use_v23_bleed and bool(econ_targets.tank_bleed_active):
                            tank_bleed_active = True
                            if hws_tank_temp_k is None and self.hws_temp_sensor_idx is not None:
                                raw_tw = float(obs_arr[self.hws_temp_sensor_idx])
                                if math.isfinite(raw_tw) and 280.0 <= raw_tw <= 380.0:
                                    hws_tank_temp_k = raw_tw
                        if self.use_v33_physics:
                            raw_csat = getattr(econ_targets, "force_cold_sat", None)
                            if raw_csat is not None:
                                csat_arr = np.asarray(raw_csat, dtype=bool)
                                if csat_arr.shape == (self.n_ahu,):
                                    force_cold_sat_ahu = csat_arr
                            raw_btf = getattr(econ_targets, "bleed_tank_floor_k", None)
                            if raw_btf is not None and math.isfinite(float(raw_btf)):
                                bleed_tank_floor_k = float(raw_btf)

        # Building-wide vectorized zone errors and AHU reductions in one C pass.
        signed_cool = t_all - hi_eff_all
        cool_err = np.maximum(0.0, signed_cool)
        heat_err = np.maximum(0.0, lo_eff_all - t_all)

        ahu_max_signed_cool = np.maximum.reduceat(signed_cool, starts)
        ahu_max_cool = np.maximum.reduceat(cool_err, starts)
        ahu_max_heat = np.maximum.reduceat(heat_err, starts)
        if self.use_economic_mpc and active_precond:
            if self.use_v33_physics:
                precond_tank_ok = (hws_tank_temp_k is None) or (hws_tank_temp_k >= 340.0)
                if precond_tank_ok:
                    slab_def_ne = np.zeros(n_ne, dtype=np.float64)
                    obs_mass = getattr(self._economic_planner, "mass_observer", None)
                    t_mass = getattr(obs_mass, "t_mass", None) if obs_mass is not None else None
                    if t_mass is not None and len(t_mass) == self.n_ahu:
                        tm_ne = t_mass[self._nonempty_ahu_arr]
                        slab_def_ne = np.where(
                            np.isfinite(tm_ne),
                            np.maximum(0.0, self.comfort_temp_window[0] - tm_ne),
                            0.0,
                        )
                    emerg_pre = np.clip(
                        np.maximum((ahu_max_heat - 2.0) / 2.0, np.where(ahu_max_heat > 0.5, (slab_def_ne - 2.5) / 5.0, 0.0)),
                        0.0,
                        1.0,
                    )
                    ahu_heat_p_cap_norm = np.where(
                        emerg_pre > 0.0,
                        np.maximum(ahu_heat_p_cap_norm, -0.50 + emerg_pre * 0.20),
                        ahu_heat_p_cap_norm,
                    )
            else:
                emerg_pre = np.clip((ahu_max_heat - 2.0) / 2.0, 0.0, 1.0)
                ahu_heat_p_cap_norm = np.where(
                    emerg_pre > 0.0,
                    np.maximum(ahu_heat_p_cap_norm, -0.50 + emerg_pre * 0.90),
                    ahu_heat_p_cap_norm,
                )
        ahu_inside_mean = (
            ne_mean_cached if ne_mean_cached is not None else (np.add.reduceat(t_all, starts) / n_z_arr)
        )
        ahu_max_temp = ne_max_cached if ne_max_cached is not None else np.maximum.reduceat(t_all, starts)

        cur_p_pa_arr = np.array(
            [
                max((self.ahu_pressure_norm[self._nonempty_ahu[k]] + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA, MIN_STATIC_PRESSURE_PA)
                for k in range(n_ne)
            ],
            dtype=np.float64,
        )
        fl_max_cur_ne = VAV_MAX_AIRFLOW_M3S * np.sqrt(cur_p_pa_arr / STATIC_PRESSURE_MAX_PA)
        fl_max_cur_z = fl_max_cur_ne[self._zone_ahu_idx]

        # Vectorized zone integral updates across all N_z zones at once.
        ref_oat = (
            self._oat_ema
            if (self._oat_ema is not None and math.isfinite(self._oat_ema))
            else mean_oat_val
        )
        warm_cool_regime = bool(
            self.use_v23_bleed
            and ref_oat is not None
            and math.isfinite(ref_oat)
            and ref_oat > V23_COOL_DECAY_MIN_OAT_K
        )
        cool_decay_db = V23_COOL_DECAY_DEADBAND_K if warm_cool_regime else 0.35
        fc = self._zone_cool_int
        fh = self._zone_heat_int
        if unocc_frost_mode:
            fc.fill(0.0)
            fh.fill(0.0)
        elif is_coast:
            fc *= 0.75
            fh *= 0.75
        else:
            has_heat = heat_err > 0.0
            has_cool = cool_err > 0.0
            if active_hold_mode:
                fc_cand = np.where(
                    t_all < (hi_eff_all - cool_decay_db),
                    np.maximum(0.0, fc - 0.05 * ((hi_eff_all - cool_decay_db) - t_all)),
                    fc,
                )
                fh_dec = np.maximum(0.0, fh - 0.12 * (t_all - lo_eff_all))
                fh_cand = np.where(
                    t_all > (lo_eff_all + 0.8),
                    fh_dec * 0.5,
                    np.where(t_all > lo_eff_all, fh_dec, fh),
                )
            else:
                fc_cand = fc * 0.5
                fh_cand = fh * 0.5

            fc_new = np.where(
                has_heat,
                0.0,
                np.where(has_cool, np.minimum(fl_max_cur_z, fc + 0.025 * cool_err), fc_cand),
            )
            fh_new = np.where(
                has_cool,
                0.0,
                np.where(
                    has_heat,
                    np.minimum(fl_max_cur_z * self.cfg.max_heat_damper, fh + HEAT_FLOW_KI * heat_err),
                    fh_cand,
                ),
            )
            if active_hold_mode and any(self.ahu_coasting):
                coast_ahu = np.array([self.ahu_coasting[i] for i in self._nonempty_ahu], dtype=bool)
                coast_z = coast_ahu[self._zone_ahu_idx]
                self._zone_cool_int = np.where(coast_z, fc * 0.96, fc_new)
                self._zone_heat_int = np.where(coast_z, fh * 0.96, fh_new)
            else:
                self._zone_cool_int = fc_new
                self._zone_heat_int = fh_new
            if ahu_frost_ne is not None and ahu_frost_ne.any():
                ahu_frost_z = ahu_frost_ne[self._zone_ahu_idx]
                self._zone_cool_int[ahu_frost_z] = 0.0
                self._zone_heat_int[ahu_frost_z] = 0.0
            fc = self._zone_cool_int
            fh = self._zone_heat_int

        if active_hold_mode:
            ahu_min_heat_hr = np.minimum.reduceat(t_all - s_lo_all, starts)
            ahu_min_cool_hr = np.minimum.reduceat(s_hi_all - t_all, starts)
            fc_active = np.where(t_all > (lo_eff_all + 0.8), fc, 0.0)
            fh_active = np.where(t_all < (hi_eff_all - 0.8), fh, 0.0)
        elif is_coast:
            ahu_min_heat_hr = None
            ahu_min_cool_hr = None
            fc_active = fc
            fh_active = fh
        else:
            ahu_min_heat_hr = None
            ahu_min_cool_hr = None
            fc_active = np.zeros(self._n_zones, dtype=np.float64)
            if mixed_per_ahu_precond and ahu_precond_ne is not None:
                precond_z = ahu_precond_ne[self._zone_ahu_idx]
                fh_active = np.where(precond_z & (t_all < (hi_eff_all - 0.8)), fh, 0.0)
            else:
                fh_active = (
                    np.where(t_all < (hi_eff_all - 0.8), fh, 0.0)
                    if active_precond
                    else np.zeros(self._n_zones, dtype=np.float64)
                )

        cool_active_mask = (cool_err > 0.0) | (fc_active > 0.015)
        heat_active_mask = (heat_err > 0.0) | (fh_active > 0.015)
        ahu_any_cool = np.maximum.reduceat(cool_active_mask.view(np.uint8), starts) > 0
        ahu_any_heat = np.maximum.reduceat(heat_active_mask.view(np.uint8), starts) > 0
        ahu_max_fc_active = np.maximum.reduceat(fc_active, starts)

        zone_base_flow = np.where(
            cool_active_mask,
            self._z_flow_scale * (0.65 * cool_err / np.maximum(t_all - 288.0, 2.5)) + fc_active,
            0.0,
        ) + np.where(
            heat_active_mask,
            self._z_flow_scale * (HEAT_FLOW_KP * heat_err / np.maximum(VAV_MAX_DISCHARGE_K - t_all, 4.0)) + fh_active,
            0.0,
        )
        ahu_base_flow = np.add.reduceat(zone_base_flow, starts)

        # Pass A (scalar over N_a AHUs): classify OFF / HOLD_IDLE / COOL / HEAT / FLUSH and compute cooling T_sup.
        ahu_mode = np.zeros(n_ne, dtype=np.int32)  # 0=off/handled, 2=cool, 3=heat, 4=night_flush
        ahu_t_sup_out = np.full(n_ne, 295.0, dtype=np.float64)
        ahu_u_out = np.ones(n_ne, dtype=np.float64)
        ahu_hot_oat = np.zeros(n_ne, dtype=bool)
        ahu_t_mixed = np.empty(n_ne, dtype=np.float64)
        ahu_has_t_mixed = np.zeros(n_ne, dtype=bool)

        c_lo_win, c_hi_win = self.comfort_temp_window
        fl_max_200 = self._fl_max_200
        hws_hyst_k = self.cfg.hws_hyst_k
        cool_keys: np.ndarray | None = None

        for k in range(n_ne):
            i = self._nonempty_ahu[k]
            if ahu_flush_ne is not None and ahu_flush_ne[k]:
                ahu_mode[k] = 4
                continue
            if unocc_frost_mode and not self.ahu_frost_active[i]:
                continue
            if ahu_asleep_ne is not None and ahu_asleep_ne[k]:
                continue
            ctrl = self.ahu_controllers[i]
            any_c = bool(ahu_any_cool[k])
            any_h = bool(ahu_any_heat[k])
            max_c = float(ahu_max_cool[k])
            max_h = float(ahu_max_heat[k])

            if active_hold_mode:
                min_chr = float(ahu_min_cool_hr[k])
                min_hhr = float(ahu_min_heat_hr[k])
                base_cool_m = (
                    float(ahu_eff_margin_cool_ne[k])
                    if (self.use_economic_mpc and ahu_eff_margin_cool_ne is not None)
                    else self.cfg.margin_cool_k
                )
                if self.use_v33_physics:
                    base_heat_m = (
                        float(ahu_eff_margin_heat_ne[k])
                        if (self.use_economic_mpc and ahu_eff_margin_heat_ne is not None)
                        else self.cfg.margin_heat_k
                    )
                    oat_k_val = ahu_oats[i]
                    cool_enter_margin = min(COAST_ENTER_MARGIN_K, max(0.24, base_cool_m))
                    cool_wake_margin = min(COAST_WAKE_MARGIN_K, max(0.20, 0.75 * cool_enter_margin))
                    if oat_k_val is not None and oat_k_val > 278.0:
                        heat_enter_margin = min(COAST_ENTER_MARGIN_K, max(0.18, base_heat_m))
                        heat_wake_margin = min(COAST_WAKE_MARGIN_K, 0.70 * heat_enter_margin)
                    else:
                        heat_enter_margin = COAST_ENTER_MARGIN_K
                        heat_wake_margin = COAST_WAKE_MARGIN_K
                else:
                    cool_enter_margin = (
                        min(COAST_ENTER_MARGIN_K, base_cool_m)
                        if self.use_v23_bleed
                        else COAST_ENTER_MARGIN_K
                    )
                    heat_enter_margin = COAST_ENTER_MARGIN_K
                    cool_wake_margin = (
                        min(COAST_WAKE_MARGIN_K, 0.7 * cool_enter_margin)
                        if self.use_v23_bleed
                        else COAST_WAKE_MARGIN_K
                    )
                    heat_wake_margin = COAST_WAKE_MARGIN_K
                if self.ahu_coasting[i]:
                    stay_off = (min_chr > cool_wake_margin and min_hhr > heat_wake_margin) or (
                        self.ahu_state_steps[i] < MIN_OFF_STEPS and min_chr > 0.0 and min_hhr > 0.0
                    )
                    if stay_off:
                        self._shut_ahu_off(i, discrete, ctrl)
                        continue
                    self.ahu_coasting[i] = False
                else:
                    min_ahu_flow_200 = n_z_arr[k] * MIN_DAMPER_FLOOR * fl_max_200
                    if (
                        self.ahu_is_on[i]
                        and self.ahu_state_steps[i] >= MIN_ON_STEPS
                        and cur_p_pa_arr[k] <= 250.0
                        and max_c == 0.0
                        and max_h == 0.0
                        and min_chr >= cool_enter_margin
                        and min_hhr >= heat_enter_margin
                        and ((not any_c and not any_h) or ahu_base_flow[k] < OFF_CYCLE_ENTER_MULT * min_ahu_flow_200)
                    ):
                        self.ahu_coasting[i] = True
                        self._shut_ahu_off(i, discrete, ctrl)
                        continue
                    if not any_c and not any_h:
                        if self.ahu_is_on[i] and self.ahu_state_steps[i] < MIN_ON_STEPS:
                            self._hold_ahu_min_on_idle(i, continuous, discrete, ctrl)
                        else:
                            self.ahu_coasting[i] = True
                            self._shut_ahu_off(i, discrete, ctrl)
                        continue
            elif not any_c and not any_h:
                is_ahu_frost = unocc_frost_mode or (ahu_frost_ne is not None and ahu_frost_ne[k])
                if is_ahu_frost and self.ahu_is_on[i] and self.ahu_state_steps[i] < MIN_ON_STEPS:
                    self._hold_ahu_min_on_idle(i, continuous, discrete, ctrl)
                else:
                    self._shut_ahu_off(i, discrete, ctrl, clear_cool_int=is_ahu_frost)
                continue

            oat = ahu_oats[i]
            hot_oat = (oat is not None) and (oat > c_hi_win)
            ahu_hot_oat[k] = hot_oat
            if self.use_v33_physics:
                if hot_oat and oat > c_hi_win + 4.0:
                    ignore_mild_hot_heat = (max_h < 0.90) or (max_c > 0.0)
                else:
                    ignore_mild_hot_heat = hot_oat and max_h < hws_hyst_k
                inside_mean_k = float(ahu_inside_mean[k])
                t_mix_70 = (0.7 * inside_mean_k + 0.3 * oat) if oat is not None else None
                joint_heat_freecool = (
                    any_h
                    and any_c
                    and (not ignore_mild_hot_heat)
                    and (t_mix_70 is not None)
                    and (t_mix_70 < inside_mean_k - 1.5)
                    and (max_c <= 1.8)
                )
                cool_dominates = (not joint_heat_freecool) and any_c and (
                    (not any_h) or ignore_mild_hot_heat or (max_c > 0.0 and max_c >= 0.8 * max_h)
                )
            else:
                if self.use_economic_mpc and hot_oat and oat > c_hi_win + 2.0:
                    ignore_mild_hot_heat = (max_h < 0.90) or (max_c > 0.0)
                else:
                    ignore_mild_hot_heat = hot_oat and max_h < hws_hyst_k
                cool_dominates = any_c and (
                    (not any_h) or ignore_mild_hot_heat or (max_c > 0.0 and max_c >= 0.8 * max_h)
                )

            if cool_dominates:
                if cool_keys is None:
                    cool_keys = np.where(cool_active_mask, cool_err + 0.5 * fc_active, -1.0)
                s_idx, e_idx = self._ahu_slices[i]
                best_pos = s_idx + int(cool_keys[s_idx:e_idx].argmax())
                hi_band_ref = float(hi_eff_all[best_pos])
                t_sup_hi = hi_band_ref - 0.8
                max_drop = max(0.0, t_sup_hi - SUPPLY_AIR_MIN_K)
                max_signed_cd = float(ahu_max_signed_cool[k])
                max_fc_a = float(ahu_max_fc_active[k])
                pi_err = max_c
                ahu_cool_decay_db = (
                    V23_COOL_DECAY_DEADBAND_K
                    if (self.use_v23_bleed and oat is not None and oat > V23_COOL_DECAY_MIN_OAT_K)
                    else 0.35
                )
                if (oat is not None and oat > hi_band_ref) and max_signed_cd >= -ahu_cool_decay_db:
                    pi_err = max(max_c, 0.35 * min(1.0, max_fc_a / 0.25))

                p_drop = self.cfg.cool_gain * max_c
                sat_floor: float | None = None
                if (
                    self.use_v33_physics
                    and force_cold_sat_ahu is not None
                    and bool(force_cold_sat_ahu[i])
                    and not any_h
                ):
                    min_hhr_k = (
                        float(ahu_min_heat_hr[k])
                        if (active_hold_mode and ahu_min_heat_hr is not None)
                        else 2.0
                    )
                    if min_hhr_k >= 1.2:
                        sat_floor = SUPPLY_AIR_MIN_K
                    elif min_hhr_k > 0.4:
                        sat_floor = SUPPLY_AIR_MIN_K + ((1.2 - min_hhr_k) / 0.8) * 5.0

                if max_signed_cd < -ahu_cool_decay_db and max_c == 0.0:
                    self.ahu_cool_integral[i] = max(0.0, self.ahu_cool_integral[i] - 0.15)
                elif pi_err > 0.0:
                    if sat_floor is not None and self.ahu_t_sup[i] is not None:
                        target_int = min(max_drop, max(0.0, (t_sup_hi - sat_floor) - p_drop))
                        if self.ahu_cool_integral[i] < target_int:
                            self.ahu_cool_integral[i] = min(target_int, self.ahu_cool_integral[i] + 2.5)
                        else:
                            self.ahu_cool_integral[i] = min(self.ahu_cool_integral[i], max_drop)
                    elif p_drop + self.ahu_cool_integral[i] < max_drop:
                        self.ahu_cool_integral[i] = min(
                            max_drop, self.ahu_cool_integral[i] + self.cfg.ki_ahu * pi_err
                        )
                    else:
                        self.ahu_cool_integral[i] = min(self.ahu_cool_integral[i], max_drop)

                t_sup_target = min(
                    t_sup_hi, max(SUPPLY_AIR_MIN_K, t_sup_hi - p_drop - self.ahu_cool_integral[i])
                )
                if self.ahu_t_sup[i] is not None:
                    alpha = (
                        min(1.0, max(0.75, self.cfg.kp_ahu))
                        if sat_floor is not None
                        else min(1.0, max(0.1, self.cfg.kp_ahu))
                    )
                    t_sup = self.ahu_t_sup[i] + alpha * (t_sup_target - self.ahu_t_sup[i])
                else:
                    t_sup = (
                        max(SUPPLY_AIR_MIN_K + T_SUP_COLD_SAT_MARGIN_K + 0.5, t_sup_target)
                        if sat_floor is not None
                        else t_sup_target
                    )
                t_sup = min(t_sup_hi, max(SUPPLY_AIR_MIN_K, t_sup))
                self.ahu_t_sup[i] = t_sup
                ahu_t_sup_out[k] = t_sup
                ahu_u_out[k] = self._t_sup_to_norm(t_sup)
                ahu_mode[k] = 2
            else:
                self.ahu_cool_integral[i] = 0.0
                self.ahu_t_sup[i] = None
                if ignore_mild_hot_heat:
                    if active_hold_mode and self.ahu_is_on[i] and self.ahu_state_steps[i] < MIN_ON_STEPS:
                        self._hold_ahu_min_on_idle(i, continuous, discrete, ctrl)
                    else:
                        if active_hold_mode:
                            self.ahu_coasting[i] = True
                        self._shut_ahu_off(i, discrete, ctrl)
                    continue
                if oat is not None:
                    ahu_has_t_mixed[k] = True
                    ahu_t_mixed[k] = 0.7 * float(ahu_inside_mean[k]) + 0.3 * oat
                ahu_mode[k] = 3

        if not np.any(ahu_mode > 0):
            return self._emit_hws_command(continuous, discrete, 0.0, None)

        # Building-wide vectorized zone commands (single C pass across all N_z zones).
        z_mode = ahu_mode[self._zone_ahu_idx]
        z_is_cool = z_mode == 2
        z_is_heat = z_mode == 3

        dampers = np.zeros(self._n_zones, dtype=np.float64)
        reheats = np.zeros(self._n_zones, dtype=np.float64)

        cool_zones = z_is_cool & cool_active_mask
        if np.any(cool_zones):
            t_sup_z = ahu_t_sup_out[self._zone_ahu_idx]
            dt_air = np.maximum(t_all - t_sup_z, 2.5)
            d_cool = np.clip((self._z_flow_scale * (0.65 * cool_err / dt_air) + fc_active) / fl_max_cur_z, 0.0, 1.0)
            dampers = np.where(cool_zones, d_cool, dampers)

        mixed_heat = z_is_cool & heat_active_mask & (~cool_active_mask)
        if np.any(mixed_heat):
            hot_z = ahu_hot_oat[self._zone_ahu_idx]
            if self.use_economic_mpc:
                hot_heat_guard = np.where(hot_z, np.maximum(hws_hyst_k, 0.90), 0.0)
                sig_mixed = mixed_heat & (heat_err >= hot_heat_guard)
            else:
                sig_mixed = mixed_heat & ((~hot_z) | (heat_err >= hws_hyst_k))
            if np.any(sig_mixed):
                r_mixed = np.clip(
                    np.maximum(
                        heat_err / self._z_reheat_full_k,
                        fh_active / np.maximum(1e-6, MIN_DAMPER_FLOOR * fl_max_cur_z),
                    ),
                    0.0,
                    1.0,
                )
                reheats = np.where(sig_mixed, r_mixed, reheats)
                if self.use_v33_physics:
                    t_sup_z_m = ahu_t_sup_out[self._zone_ahu_idx]
                    dt_heat_m = np.maximum(VAV_MAX_DISCHARGE_K - t_all, 4.0)
                    d_mixed = np.clip(
                        (self._z_flow_scale * (HEAT_FLOW_KP * heat_err / dt_heat_m) + fh_active) / fl_max_cur_z,
                        0.0,
                        0.45,
                    )
                    allow_open = sig_mixed & (t_sup_z_m >= 291.5) & (heat_err > 0.6)
                    dampers = np.where(allow_open, d_mixed, dampers)

        heat_zones = z_is_heat & heat_active_mask
        if np.any(heat_zones):
            dt_heat = np.maximum(VAV_MAX_DISCHARGE_K - t_all, 4.0)
            d_raw = (self._z_flow_scale * (HEAT_FLOW_KP * heat_err / dt_heat) + fh_active) / fl_max_cur_z
            tier1 = (d_raw <= MIN_DAMPER_FLOOR) & (heat_err < 0.40)
            d_heat = np.where(tier1, 0.0, np.clip(d_raw, MIN_DAMPER_FLOOR, self.cfg.max_heat_damper))
            r_heat = np.where(
                tier1,
                np.clip(np.maximum(d_raw / MIN_DAMPER_FLOOR, heat_err / self._z_reheat_full_k), 0.0, 1.0),
                1.0,
            )
            dampers = np.where(heat_zones, d_heat, dampers)
            reheats = np.where(heat_zones, r_heat, reheats)

        if self.use_v33_physics:
            free_cool_zones = z_is_heat & (~heat_active_mask) & cool_active_mask & ahu_has_t_mixed[self._zone_ahu_idx]
        else:
            free_cool_zones = z_is_heat & (~heat_active_mask) & (cool_err > 0.0) & ahu_has_t_mixed[self._zone_ahu_idx]
        if np.any(free_cool_zones):
            t_mix_z = ahu_t_mixed[self._zone_ahu_idx]
            fc_z_mask = free_cool_zones & (t_mix_z < (t_all - 1.0))
            if np.any(fc_z_mask):
                fc_flow_term = fc_active if self.use_v33_physics else 0.0
                d_fc = np.clip(
                    (self._z_flow_scale * (0.65 * cool_err / np.maximum(t_all - t_mix_z, 2.5)) + fc_flow_term)
                    / fl_max_cur_z,
                    0.0,
                    1.0,
                )
                dampers = np.where(fc_z_mask, d_fc, dampers)

        if ahu_flush_ne is not None and ahu_flush_ne.any():
            flush_z = ahu_flush_ne[self._zone_ahu_idx]
            d_flush = np.clip((t_all - (c_lo_win + 1.0)) / 3.0, 0.0, 1.0)
            dampers = np.where(flush_z, d_flush, dampers)
            reheats = np.where(flush_z, 0.0, reheats)

        reheat_norms = 2.0 * reheats - 1.0
        if not self._all_have_reheat:
            reheat_norms = np.where(self._z_has_reheat, reheat_norms, -1.0)

        ahu_max_reheat = np.maximum.reduceat(reheat_norms, starts)
        cool_starve_arr = (
            np.maximum.reduceat(
                (cool_active_mask & (dampers >= self.cfg.damper_starve_thresh) & (cool_err > 0.4)).view(np.uint8),
                starts,
            )
            > 0
        )
        heat_starve_arr = (
            np.maximum.reduceat(
                (heat_active_mask & (dampers >= 0.90) & (heat_err > 1.0)).view(np.uint8),
                starts,
            )
            > 0
        )

        # Effective damper with MIN_DAMPER_FLOOR on active reheat zones for 308.15 K HWS flow matching.
        rh_active = reheat_norms > -0.99
        eff_reheat_damper = np.where(rh_active, np.maximum(MIN_DAMPER_FLOOR, dampers), 0.0)
        ahu_max_reheat_eff_d = np.maximum.reduceat(eff_reheat_damper, starts)
        ahu_max_mixed_heat = (
            np.maximum.reduceat(np.where(mixed_heat & rh_active, heat_err, 0.0), starts)
            if np.any(mixed_heat)
            else None
        )

        # Pass B (scalar over N_a AHUs): finalize run status, T&R pressure, economizer, and AHU commands.
        ahu_keep_cmds = np.ones(n_ne, dtype=bool)
        max_reheat_flow_ratio = 0.0
        min_heating_oat: float | None = None
        max_heat_global = 0.0

        for k in range(n_ne):
            m_k = int(ahu_mode[k])
            if m_k == 0:
                ahu_keep_cmds[k] = False
                continue
            i = self._nonempty_ahu[k]
            ctrl = self.ahu_controllers[i]
            oat = ahu_oats[i]

            if m_k == 2:
                self._set_ahu_run(i, True, discrete, ctrl)
                inside_mean = float(ahu_inside_mean[k])
                econ_active = (oat is not None) and ((inside_mean - oat) > cur_p_pa_arr[k] * ECON_K_PER_PA)
                t_sup = float(ahu_t_sup_out[k])
                max_c = float(ahu_max_cool[k])
                max_h = float(ahu_max_heat[k])
                escalate_p = (
                    ((t_sup <= SUPPLY_AIR_MIN_K + T_SUP_COLD_SAT_MARGIN_K) or econ_active)
                    and (bool(cool_starve_arr[k]) or (max_c > 2.5 and t_sup <= SUPPLY_AIR_MIN_K + 4.0))
                )
                if max_h > 0.0 and max_c <= 2.0:
                    escalate_p = False

                p_norm = self.ahu_pressure_norm[i]
                p_norm = min(1.0, p_norm + self.cfg.p_step_up) if escalate_p else max(-1.0, p_norm - self.cfg.p_step_down)
                self.ahu_pressure_norm[i] = p_norm
                u = float(ahu_u_out[k])
                continuous[ctrl["temp_idx"]] = u
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = p_norm
                if ctrl["recirc_idx"] is not None:
                    continuous[ctrl["recirc_idx"]] = self._economizer_recirculation_from_scalars(
                        oat, inside_mean, u, p_norm
                    )
                if float(ahu_max_reheat_eff_d[k]) > 0.0:
                    new_p_pa = max((p_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA, MIN_STATIC_PRESSURE_PA)
                    eff_d_m = (
                        max(MIN_DAMPER_FLOOR, float(ahu_max_reheat_eff_d[k]))
                        if self.use_v33_physics
                        else MIN_DAMPER_FLOOR
                    )
                    max_reheat_flow_ratio = max(
                        max_reheat_flow_ratio,
                        eff_d_m * math.sqrt(new_p_pa / MIN_STATIC_PRESSURE_PA),
                    )
                    if ahu_max_mixed_heat is not None:
                        max_heat_global = max(max_heat_global, float(ahu_max_mixed_heat[k]))
                    if oat is not None:
                        min_heating_oat = oat if min_heating_oat is None else min(min_heating_oat, oat)
            elif m_k == 4:
                self.ahu_pressure_norm[i] = -1.0
                self.ahu_cool_integral[i] = 0.0
                self.ahu_t_sup[i] = None
                continuous[ctrl["temp_idx"]] = 1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                if ctrl["recirc_idx"] is not None:
                    continuous[ctrl["recirc_idx"]] = -1.0
                self._set_ahu_run(i, True, discrete, ctrl)
            else:
                if float(ahu_max_reheat[k]) <= -0.99:
                    ahu_keep_cmds[k] = False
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

                max_heat_global = max(max_heat_global, float(ahu_max_heat[k]))
                if oat is not None:
                    min_heating_oat = oat if min_heating_oat is None else min(min_heating_oat, oat)
                self._set_ahu_run(i, True, discrete, ctrl)

                u = 1.0
                if ahu_hot_oat[k] and ahu_has_t_mixed[k]:
                    if float(ahu_t_mixed[k]) > c_hi_win - 0.5 and float(ahu_max_temp[k]) > c_lo_win + 1.0:
                        u = self._t_sup_to_norm(c_hi_win - 0.5)

                p_norm = self.ahu_pressure_norm[i]
                p_cap_norm = float(ahu_heat_p_cap_norm[k])
                if heat_starve_arr[k]:
                    p_norm = min(p_cap_norm, p_norm + self.cfg.p_step_up)
                else:
                    p_norm = max(-1.0, p_norm - self.cfg.p_step_down)
                self.ahu_pressure_norm[i] = p_norm
                new_p_pa = max((p_norm + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA, MIN_STATIC_PRESSURE_PA)

                max_eff_d = float(ahu_max_reheat_eff_d[k])
                if max_eff_d > 0.0:
                    max_reheat_flow_ratio = max(
                        max_reheat_flow_ratio,
                        max_eff_d * math.sqrt(new_p_pa / MIN_STATIC_PRESSURE_PA),
                    )

                continuous[ctrl["temp_idx"]] = u
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = p_norm
                if ctrl["recirc_idx"] is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0

        # Zero zone commands on AHUs that shut OFF/IDLE in Pass B, then perform ONE vectorized scatter.
        if not np.all(ahu_keep_cmds):
            keep_z = ahu_keep_cmds[self._zone_ahu_idx]
            dampers = np.where(keep_z, dampers, 0.0)
            reheat_norms = np.where(keep_z, reheat_norms, -1.0)

        damper_norms = 2.0 * dampers - 1.0
        if self._all_have_damper:
            continuous[self._z_damper_act_idx] = damper_norms
        elif len(self._z_damper_act_idx) > 0:
            continuous[self._z_damper_act_idx] = damper_norms[self._z_has_damper]

        if self._all_have_reheat:
            continuous[self._z_reheat_act_idx] = reheat_norms
        elif len(self._z_reheat_act_idx) > 0:
            continuous[self._z_reheat_act_idx] = reheat_norms[self._z_has_reheat]

        if unocc_frost_mode:
            frost_ahu = np.array([self.ahu_frost_active[i] for i in self._nonempty_ahu], dtype=bool)
            active_sf = heat_err[frost_ahu[self._zone_ahu_idx]]
            mean_sf = float(active_sf.mean()) if len(active_sf) > 0 else 0.0
        elif ahu_asleep_ne is not None and ahu_asleep_ne.any():
            active_sf = heat_err[(~ahu_asleep_ne)[self._zone_ahu_idx]]
            mean_sf = float(active_sf.mean()) if len(active_sf) > 0 else 0.0
        else:
            mean_sf = float(heat_err.mean()) if self._n_zones > 0 else 0.0

        return self._emit_hws_command(
            continuous,
            discrete,
            max_reheat_flow_ratio,
            min_heating_oat,
            mean_sf,
            max_heat_global,
            tank_bleed_active=tank_bleed_active,
            hws_tank_temp_k=hws_tank_temp_k,
            bleed_tank_floor_k=bleed_tank_floor_k,
        )

    def _get_action_sparse_fallback(
        self,
        obs_arr: np.ndarray,
        t_all: np.ndarray,
        ahu_oats: list[float | None],
        mode: SupervisoryMode,
        active_hold_mode: bool,
        active_precond: bool,
        unocc_frost_mode: bool,
        is_coast: bool,
        continuous: np.ndarray,
        discrete: np.ndarray,
        weekend_deep_setback: bool = False,
    ) -> dict[str, Any]:
        """Rare fallback when one or more zone temperature sensors contain NaN/Inf."""
        c_lo_win, c_hi_win = self.comfort_temp_window
        fl_max_200 = self._fl_max_200
        hws_hyst_k = self.cfg.hws_hyst_k
        max_reheat_flow_ratio = 0.0
        min_heating_oat: float | None = None
        weekend_floor = max(
            V23_WEEKEND_DEEP_SETBACK_FLOOR_MIN_K,
            self.cfg.eco_frost_temp_k - V23_WEEKEND_DEEP_SETBACK_DROP_K,
        )

        for i, ctrl in enumerate(self.ahu_controllers):
            s_idx, e_idx = self._ahu_slices[i]
            if e_idx == s_idx:
                continue
            t_slice = t_all[s_idx:e_idx]
            valid = np.isfinite(t_slice)
            if not valid.any():
                self.ahu_coasting[i] = False
                self._set_ahu_run(i, False, discrete, ctrl)
                continue
            if not active_hold_mode:
                self.ahu_coasting[i] = False
            oat = ahu_oats[i]
            t_eval = t_slice[valid]
            if unocc_frost_mode:
                frost_floor = (
                    weekend_floor if weekend_deep_setback else self._frost_floor_from_oat(oat)
                )
                z_min = float(t_eval.min())
                if self.ahu_frost_active[i]:
                    if self.ahu_state_steps[i] >= MIN_ON_STEPS and z_min >= frost_floor + FROST_HYSTERESIS_K:
                        self.ahu_frost_active[i] = False
                elif z_min < frost_floor - FROST_EMERGENCY_DROP_K or (
                    z_min < frost_floor and self.ahu_state_steps[i] >= MIN_FROST_OFF_STEPS
                ):
                    self.ahu_frost_active[i] = True
                if not self.ahu_frost_active[i]:
                    self._zone_cool_int[s_idx:e_idx] = 0.0
                    self._zone_heat_int[s_idx:e_idx] = 0.0
                    self._shut_ahu_off(i, discrete, ctrl, clear_cool_int=True)
                    continue
            self._zone_cool_int[s_idx:e_idx] = 0.0
            self._zone_heat_int[s_idx:e_idx] = 0.0
            self._shut_ahu_off(i, discrete, ctrl)
        return self._emit_hws_command(continuous, discrete, max_reheat_flow_ratio, min_heating_oat)
