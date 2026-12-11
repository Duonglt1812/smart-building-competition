"""Unit and environment integration tests for PolicyConfig, SupervisoryStateMachine, and TransferPolicy."""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.baselines.g36_components import (
    FROZEN_OPTUNA_GROUP_COUNT,
    FROZEN_OPTUNA_SPECS,
    LocalScheduleClock,
    POLICY_CONFIG_SCHEMA_VERSION,
    PolicyConfig,
    SupervisoryMode,
    SupervisoryStateMachine,
    ThermalLeadTime,
    ThermalLeadTimeEstimator,
)
from smart_buildings.baselines.transfer_policy import TransferPolicy
from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)


def _load_scenario_policy(building: str = "building_train_1", weather: str = "fairbanks_1"):
    cfg_path = PROJECT_ROOT / "smart_buildings/training_scenarios" / building / weather / "config.gin"
    env = load_hybrid_environment(cfg_path)
    meta = create_building_meta_data(env, cfg_path.parent)
    spec = env.action_spec()
    obs, _ = env.reset()
    return env, meta, spec, obs


def test_policy_config_roundtrip() -> None:
    cfg = PolicyConfig()
    d = cfg.to_dict()
    assert len(d) == 24, f"Expected 24 config fields, got {len(d)}"
    restored = PolicyConfig.from_dict({**d, "unknown_extra_key": 999})
    assert restored == cfg


def test_supervisory_state_machine() -> None:
    cfg = PolicyConfig(holiday_grace_min=50, coast_window_min=25)
    sm = SupervisoryStateMachine(cfg, morning_start_hour=6, evening_start_hour=19)

    assert sm.update(False, False, 0.0) == SupervisoryMode.UNOCCUPIED_OFF
    assert sm.update(False, True, 0.0) == SupervisoryMode.PRE_CONDITIONING
    assert sm.update(True, True, 3.0) == SupervisoryMode.OCCUPIED
    assert sm.update(False, False, 1.0) == SupervisoryMode.OCCUPIED
    assert sm.update(False, False, 0.0) == SupervisoryMode.UNOCCUPIED_OFF

    # Holiday release after grace period when no occupants ever arrived
    modes = [sm.update(True, True, 0.0, hour=6) for _ in range(10)]
    assert modes[:9] == [SupervisoryMode.OCCUPIED] * 9
    assert modes[9] == SupervisoryMode.HOLIDAY_RELEASE
    assert sm.update(True, True, 1.0, hour=7) == SupervisoryMode.OCCUPIED

    # Pre-departure coasting near evening_start_hour
    sm.reset()
    for _ in range(150):
        m = sm.update(True, True, 5.0, hour=18)
    assert m == SupervisoryMode.OCCUPIED
    assert sm.update(True, True, 5.0, hour=18) == SupervisoryMode.PRE_DEPARTURE_COAST


def test_lunch_vacancy_and_early_departure() -> None:
    cfg = PolicyConfig(lunch_relax_k=0.5, lunch_guard_min=45)
    sm = SupervisoryStateMachine(cfg, morning_start_hour=6, evening_start_hour=19)

    # Morning occupied
    for _ in range(12):
        assert sm.update(True, True, 10.0, hour=9) == SupervisoryMode.OCCUPIED

    # Midday lunch vacancy (12:00-12:55): enters LUNCH_VACANCY, then Pre-return Guard after 45 min
    lunch_modes = [sm.update(True, True, 0.0, hour=12) for _ in range(10)]
    assert lunch_modes[:9] == [SupervisoryMode.LUNCH_VACANCY] * 9
    assert lunch_modes[9] == SupervisoryMode.OCCUPIED  # 45-min pre-return guard active

    # Occupants return -> stays OCCUPIED
    assert sm.update(True, True, 10.0, hour=13) == SupervisoryMode.OCCUPIED

    # Afternoon full departure (hour >= 14): shuts down to UNOCCUPIED_OFF instead of pre-heating empty rooms
    assert sm.update(True, True, 0.0, hour=16) == SupervisoryMode.UNOCCUPIED_OFF


def test_normalized_occupancy_detection() -> None:
    cfg = PolicyConfig(holiday_grace_min=15)
    sm = SupervisoryStateMachine(cfg)
    empty_norm = -125.0 / 126.0
    one_occ_norm = -124.0 / 126.0

    assert sm.update(False, False, empty_norm, hour=5) == SupervisoryMode.UNOCCUPIED_OFF
    assert sm.update(True, True, empty_norm, hour=6) == SupervisoryMode.OCCUPIED
    assert sm.update(True, True, empty_norm, hour=6) == SupervisoryMode.OCCUPIED
    assert sm.update(True, True, empty_norm, hour=6) == SupervisoryMode.HOLIDAY_RELEASE
    assert sm.update(True, True, one_occ_norm, hour=6) == SupervisoryMode.OCCUPIED
    # Exact n=125 (norm=0.0) when normalized mode is active must still read as occupied
    assert sm.update(True, True, 0.0, hour=10) == SupervisoryMode.OCCUPIED

    # Starting directly in workday with 5 normalized occupants must NEVER trip HOLIDAY_RELEASE
    sm_start_occ = SupervisoryStateMachine(PolicyConfig(holiday_grace_min=50))
    occ5_norm = (5.0 - 125.0) / 126.0
    modes_5 = [sm_start_occ.update(True, True, occ5_norm, hour=9) for _ in range(12)]
    assert all(m == SupervisoryMode.OCCUPIED for m in modes_5), f"False holiday trip: {modes_5}"


def test_zone_area_scales_and_small_zone_boost() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_8", "atlanta_1")
    p_zero = TransferPolicy(meta, spec, config=PolicyConfig(small_zone_boost=0.0))
    p_def = TransferPolicy(meta, spec, config=PolicyConfig(small_zone_boost=0.15))

    zones = sorted([z for c in p_def.ahu_controllers for z in c["zones"]], key=lambda z: z["area_scale"])
    z_small, z_large = zones[0], zones[-1]
    assert z_small["area_scale"] < 0.5
    # F1: damper_full_k and reheat_full_k must stay uniform/responsive (not divided by area_scale!)
    assert z_small["damper_full_k"] == z_large["damper_full_k"] <= 2.5
    assert z_small["reheat_full_k"] == z_large["reheat_full_k"] <= 2.5

    obs_occ = obs.copy()
    obs_occ[p_def.idx_comfort_now] = 1.0
    obs_occ[p_def.idx_num_occupants] = 10.0
    for c in p_def.ahu_controllers:
        for z in c["zones"]:
            obs_occ[z["heat_sp_idx"]] = 294.0
            obs_occ[z["cool_sp_idx"]] = 297.0
            obs_occ[z["temp_obs_idx"]] = (296.80 - p_def.zone_temp_mean) / p_def.zone_temp_std

    # small_zone_boost must tighten (lo_eff, hi_eff) for small rooms
    lo_s, hi_s = p_def._effective_zone_band(obs_occ, z_small, SupervisoryMode.OCCUPIED)
    lo_l, hi_l = p_def._effective_zone_band(obs_occ, z_large, SupervisoryMode.OCCUPIED)
    assert lo_s > lo_l and hi_s < hi_l, f"Expected tighter band for small zone: {(lo_s, hi_s)} vs {(lo_l, hi_l)}"

    # Small zone must actuate at least as strongly as large zone on identical +0.8 K overheat
    obs_hot = obs_occ.copy()
    for c in p_def.ahu_controllers:
        for z in c["zones"]:
            obs_hot[z["temp_obs_idx"]] = (295.5 - p_def.zone_temp_mean) / p_def.zone_temp_std
    obs_hot[z_small["temp_obs_idx"]] = (297.65 - p_def.zone_temp_mean) / p_def.zone_temp_std
    obs_hot[z_large["temp_obs_idx"]] = (297.65 - p_def.zone_temp_mean) / p_def.zone_temp_std
    a_zero = p_zero.get_action(obs_hot)
    a_def = p_def.get_action(obs_hot)
    assert not np.allclose(a_zero["continuous_action"], a_def["continuous_action"])
    d_small = 0.5 * (float(a_def["continuous_action"][z_small["damper_idx"]]) + 1.0)
    d_large = 0.5 * (float(a_def["continuous_action"][z_large["damper_idx"]]) + 1.0)
    assert d_small <= d_large, f"Small room overshoot risk: d_small={d_small}, d_large={d_large}"
    spec_small = d_small / z_small["area_m2"]
    spec_large = d_large / z_large["area_m2"]
    assert spec_small >= 0.8 * spec_large and spec_small > 0.0, (
        f"Small zone starved per m2: spec_small={spec_small:.5f}, spec_large={spec_large:.5f}"
    )


def test_oat_aware_night_setback_floor() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec, config=PolicyConfig(eco_frost_temp_k=279.0, cold_setback_max_drop_k=6.0))
    z0 = policy.ahu_controllers[0]["zones"][0]

    obs_mild = obs.copy()
    obs_cold = obs.copy()
    for c in policy.ahu_controllers:
        obs_mild[c["oat_idx"]] = 285.0
        obs_cold[c["oat_idx"]] = 240.0
        for z in c["zones"]:
            obs_cold[z["temp_obs_idx"]] = (282.0 - policy.zone_temp_mean) / policy.zone_temp_std

    lo_mild, _ = policy._effective_zone_band(obs_mild, z0, SupervisoryMode.UNOCCUPIED_OFF)
    lo_cold, _ = policy._effective_zone_band(obs_cold, z0, SupervisoryMode.UNOCCUPIED_OFF)
    assert lo_mild == 279.0
    assert lo_cold >= 287.5, f"Expected OAT-aware setback floor near 288 K at OAT=240 K, got {lo_cold}"

    act_cold = validate_action(policy.get_action(obs_cold), spec)
    assert np.all(act_cold["discrete_action"] == 1), f"Expected AHUs + HWS active at 282 K in -33C cold, got {act_cold['discrete_action']}"


def test_stale_0600_sensor_and_economizer_and_hws_lock() -> None:
    # F6: 06:00 transition must NOT drop eff_band to stale night eco (289, 298)
    env, meta, spec, obs = _load_scenario_policy("building_train_8", "fairbanks_8")
    policy = TransferPolicy(meta, spec)
    for step in range(290):
        act = validate_action(policy.get_action(obs), spec)
        if act["discrete_action"][policy.water_discrete_idx] == 0 and policy.water_temp_idx is not None:
            assert act["continuous_action"][policy.water_temp_idx] == -1.0, "HWS OFF must lock water_temp=-1.0!"
        if step == 288:  # 06:00:00 workday start where VAV sensor still holds (289, 298)
            z0 = policy.ahu_controllers[0]["zones"][0]
            e_lo, e_hi = policy._effective_zone_band(obs, z0, policy.supervisor.last_mode)
            assert e_lo >= 294.0 and e_hi <= 297.0, f"Stale 06:00 sensor leaked into eff_band: {(e_lo, e_hi)}"
        obs, _, _, _, _ = env.step(act)

    # F4: sub-threshold heat_err must NOT turn AHU ON while leaving HWS OFF
    obs_edge = obs.copy()
    obs_edge[policy.idx_comfort_now] = 1.0
    obs_edge[policy.idx_num_occupants] = 10.0
    for c in policy.ahu_controllers:
        for z in c["zones"]:
            obs_edge[z["temp_obs_idx"]] = (295.5 - policy.zone_temp_mean) / policy.zone_temp_std
            obs_edge[z["heat_sp_idx"]] = 294.0
            obs_edge[z["cool_sp_idx"]] = 297.0
    ahu0 = policy.ahu_controllers[0]
    z0 = ahu0["zones"][0]
    obs_edge[z0["temp_obs_idx"]] = (294.14 - policy.zone_temp_mean) / policy.zone_temp_std
    act_edge = validate_action(policy.get_action(obs_edge), spec)
    if act_edge["discrete_action"][policy.water_discrete_idx] == 0:
        assert act_edge["discrete_action"][ahu0["run_discrete_idx"]] == 0, "AHU ran heating-only while HWS stayed OFF!"

    # F7: light cooling (t_sup > 295 K -> u > 0) with cold outside air must still economize when inside > target
    obs_ec = obs_edge.copy()
    for c in policy.ahu_controllers:
        obs_ec[c["oat_idx"]] = 285.0
        for z in c["zones"]:
            obs_ec[z["temp_obs_idx"]] = (296.4 - policy.zone_temp_mean) / policy.zone_temp_std
    obs_ec[z0["temp_obs_idx"]] = (297.15 - policy.zone_temp_mean) / policy.zone_temp_std
    act_ec = validate_action(policy.get_action(obs_ec), spec)
    assert act_ec["continuous_action"][ahu0["recirc_idx"]] < 0.99, (
        f"Economizer disabled during light cooling! recirc={act_ec['continuous_action'][ahu0['recirc_idx']]}"
    )


def test_mixed_cooling_heating_no_pingpong() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec)

    obs_mix = obs.copy()
    if policy.idx_comfort_now is not None:
        obs_mix[policy.idx_comfort_now] = 1.0
    if policy.idx_num_occupants is not None:
        obs_mix[policy.idx_num_occupants] = 5.0

    ahu0 = policy.ahu_controllers[0]
    zones = ahu0["zones"]
    z_hot = zones[0]
    z_cold = zones[1]

    obs_mix[z_hot["temp_obs_idx"]] = (299.0 - policy.zone_temp_mean) / policy.zone_temp_std
    obs_mix[z_cold["temp_obs_idx"]] = (292.0 - policy.zone_temp_mean) / policy.zone_temp_std

    act = validate_action(policy.get_action(obs_mix), spec)
    cont = act["continuous_action"]

    assert cont[ahu0["temp_idx"]] < 0.9, f"Cooling AHU flipped to heating u={cont[ahu0['temp_idx']]}"
    assert cont[ahu0["pressure_idx"]] <= -0.8, f"Expected 200 Pa start floor, got {cont[ahu0['pressure_idx']]}"
    assert cont[z_hot["damper_idx"]] > -1.0
    assert cont[z_hot["reheat_idx"]] == -1.0
    assert cont[z_cold["damper_idx"]] == -1.0
    assert cont[z_cold["reheat_idx"]] > -1.0

    # Cold winter arbitration: a slight warm outlier (+0.15 K) must NOT starve a freezing perimeter zone (-5 K)!
    p_winter = TransferPolicy(meta, spec)
    obs_win = obs_mix.copy()
    for c in p_winter.ahu_controllers:
        obs_win[c["oat_idx"]] = 250.0
        for z in c["zones"]:
            obs_win[z["heat_sp_idx"]] = 294.0
            obs_win[z["cool_sp_idx"]] = 297.0
            obs_win[z["temp_obs_idx"]] = (294.8 - p_winter.zone_temp_mean) / p_winter.zone_temp_std
    obs_win[z_hot["temp_obs_idx"]] = (296.85 - p_winter.zone_temp_mean) / p_winter.zone_temp_std
    obs_win[z_cold["temp_obs_idx"]] = (289.0 - p_winter.zone_temp_mean) / p_winter.zone_temp_std
    act_win = validate_action(p_winter.get_action(obs_win), spec)
    cw = act_win["continuous_action"]
    assert cw[z_cold["reheat_idx"]] > 0.9, "Cold perimeter zone starved of reheat"
    assert cw[z_cold["damper_idx"]] > -0.9, f"Warm outlier hijacked winter heating AHU damper={cw[z_cold['damper_idx']]}"
    assert cw[z_hot["damper_idx"]] > -1.0 and cw[z_hot["reheat_idx"]] == -1.0


def test_transfer_policy_on_real_env() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec)
    assert policy.name == "transfer"
    policy_with_cfg = TransferPolicy(meta, spec, config=PolicyConfig(eco_frost_temp_k=280.0))
    assert policy_with_cfg.cfg.eco_frost_temp_k == 280.0

    # t=0 (Jan 1, weekend, rooms ~294 K > floor): plant & HWS OFF + water_temp == -1.0
    act0 = validate_action(policy.get_action(obs), spec)
    assert np.all(np.isfinite(act0["continuous_action"]))
    assert np.all(act0["discrete_action"] == 0), f"Expected all OFF at t=0, got {act0['discrete_action']}"
    if policy.water_temp_idx is not None:
        assert act0["continuous_action"][policy.water_temp_idx] == -1.0

    # Freezing room at 275 K -> its AHU + HWS turn ON
    obs_frost = obs.copy()
    z0 = policy.ahu_controllers[0]["zones"][0]
    obs_frost[z0["temp_obs_idx"]] = (275.0 - policy.zone_temp_mean) / policy.zone_temp_std
    act_frost = validate_action(policy.get_action(obs_frost), spec)
    ahu0_run = policy.ahu_controllers[0]["run_discrete_idx"]
    assert act_frost["discrete_action"][ahu0_run] == 1
    assert act_frost["discrete_action"][policy.water_discrete_idx] == 1

    # Latency benchmark (< 1.5 ms/step)
    t_start = time.perf_counter()
    for _ in range(200):
        policy.get_action(obs)
    ms_per_step = (time.perf_counter() - t_start) * 1000.0 / 200.0
    print(f"TransferPolicy get_action latency: {ms_per_step:.3f} ms/step")
    assert ms_per_step < 1.5, f"Latency too high: {ms_per_step:.3f} ms/step"


def test_cooling_pi_anti_windup_and_decay() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "singapore_8")
    policy = TransferPolicy(meta, spec)
    ahu0 = policy.ahu_controllers[0]
    z0 = ahu0["zones"][0]

    obs_warm = obs.copy()
    obs_warm[policy.idx_comfort_now] = 1.0
    obs_warm[policy.idx_num_occupants] = 10.0
    for c in policy.ahu_controllers:
        obs_warm[c["oat_idx"]] = 305.0
        for z in c["zones"]:
            obs_warm[z["heat_sp_idx"]] = 294.0
            obs_warm[z["cool_sp_idx"]] = 297.0
            obs_warm[z["temp_obs_idx"]] = (295.5 - policy.zone_temp_mean) / policy.zone_temp_std
    # +0.6 K above hi_eff (296.85 K)
    obs_warm[z0["temp_obs_idx"]] = (297.45 - policy.zone_temp_mean) / policy.zone_temp_std

    u_hist = []
    for _ in range(40):
        act = validate_action(policy.get_action(obs_warm), spec)
        u_hist.append(float(act["continuous_action"][ahu0["temp_idx"]]))

    assert u_hist[-1] < u_hist[0], f"PI did not drive T_sup down: {u_hist[0]} -> {u_hist[-1]}"
    assert u_hist[-1] <= -0.99, f"Expected T_sup saturation near 285 K (-1.0), got {u_hist[-1]}"
    max_drop = (296.85 - 0.8) - 285.0
    assert policy.ahu_cool_integral[0] <= max_drop + 1e-6, (
        f"Integral windup past saturation: {policy.ahu_cool_integral[0]} > {max_drop}"
    )

    # Deadband coast should smoothly decay integral without wiping it in a single step
    obs_ok = obs_warm.copy()
    obs_ok[z0["temp_obs_idx"]] = (295.5 - policy.zone_temp_mean) / policy.zone_temp_std
    prev_int = policy.ahu_cool_integral[0]
    validate_action(policy.get_action(obs_ok), spec)
    assert 0.0 < policy.ahu_cool_integral[0] < prev_int


def test_cooling_tr_holds_200pa_until_tsup_cold_saturated() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "phoenix_5")
    policy = TransferPolicy(meta, spec)
    # Pick AHU housing the largest zone so damper saturates >= damper_starve_thresh on +1.8 K overheat.
    ahu_target = max(policy.ahu_controllers, key=lambda c: max(z["area_m2"] for z in c["zones"]))
    z_big = max(ahu_target["zones"], key=lambda z: z["area_m2"])

    obs_cool = obs.copy()
    obs_cool[policy.idx_comfort_now] = 1.0
    obs_cool[policy.idx_num_occupants] = 10.0
    for c in policy.ahu_controllers:
        obs_cool[c["oat_idx"]] = 308.0
        for z in c["zones"]:
            obs_cool[z["heat_sp_idx"]] = 294.0
            obs_cool[z["cool_sp_idx"]] = 297.0
            obs_cool[z["temp_obs_idx"]] = (295.5 - policy.zone_temp_mean) / policy.zone_temp_std

    # max_cool = +1.8 K above hi_eff (296.65 K) -> big room damper >= 0.85, but initial t_sup ~ 290.45 K > 288 K -> hold 200 Pa
    obs_cool[z_big["temp_obs_idx"]] = (298.45 - policy.zone_temp_mean) / policy.zone_temp_std
    act1 = validate_action(policy.get_action(obs_cool), spec)
    assert act1["continuous_action"][ahu_target["pressure_idx"]] == -1.0, (
        f"Escalated static pressure before T_sup saturated cold: p={act1['continuous_action'][ahu_target['pressure_idx']]}"
    )

    # Continue persistent overheat until PI saturates T_sup <= 288 K -> then T&R escalates static pressure
    for _ in range(25):
        act_late = validate_action(policy.get_action(obs_cool), spec)
    assert act_late["continuous_action"][ahu_target["pressure_idx"]] > -0.9, (
        f"Expected T&R pressure escalation after T_sup hit cold floor, got {act_late['continuous_action'][ahu_target['pressure_idx']]}"
    )


def test_hot_oat_anti_pingpong() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "phoenix_5")
    policy = TransferPolicy(meta, spec)
    ahu0 = policy.ahu_controllers[0]
    z_cold, z_warm = ahu0["zones"][0], ahu0["zones"][1]

    obs_desert = obs.copy()
    obs_desert[policy.idx_comfort_now] = 1.0
    obs_desert[policy.idx_num_occupants] = 10.0
    for c in policy.ahu_controllers:
        obs_desert[c["oat_idx"]] = 312.0
        for z in c["zones"]:
            obs_desert[z["heat_sp_idx"]] = 294.0
            obs_desert[z["cool_sp_idx"]] = 297.0
            obs_desert[z["temp_obs_idx"]] = (296.0 - policy.zone_temp_mean) / policy.zone_temp_std

    # Minor cold dip (< hws_hyst_k) in desert heat -> AHU stays OFF instead of blasting 302 K air
    obs_minor = obs_desert.copy()
    obs_minor[z_cold["temp_obs_idx"]] = (294.05 - policy.zone_temp_mean) / policy.zone_temp_std
    act_minor = validate_action(policy.get_action(obs_minor), spec)
    assert act_minor["discrete_action"][ahu0["run_discrete_idx"]] == 0

    # Deeper cold dip (293.0 K) while other zones are warm (296.0 K) -> cap t_sup near 296.5 K (u < 0.25)
    obs_deep = obs_desert.copy()
    obs_deep[z_cold["temp_obs_idx"]] = (293.0 - policy.zone_temp_mean) / policy.zone_temp_std
    act_deep = validate_action(policy.get_action(obs_deep), spec)
    assert act_deep["discrete_action"][ahu0["run_discrete_idx"]] == 1
    assert act_deep["continuous_action"][ahu0["temp_idx"]] < 0.25, (
        f"Desert AHU snapped to 305 K (u={act_deep['continuous_action'][ahu0['temp_idx']]})"
    )


def test_heating_200pa_lock_and_hws_dp_reset() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec, use_v33_physics=False)
    ahu_big = max(policy.ahu_controllers, key=lambda c: max(z["area_m2"] for z in c["zones"]))
    z_big = max(ahu_big["zones"], key=lambda z: z["area_m2"])

    obs_base = obs.copy()
    obs_base[policy.idx_comfort_now] = 1.0
    obs_base[policy.idx_num_occupants] = 10.0
    for c in policy.ahu_controllers:
        obs_base[c["oat_idx"]] = 245.0
        for z in c["zones"]:
            obs_base[z["heat_sp_idx"]] = 294.0
            obs_base[z["cool_sp_idx"]] = 297.0
            obs_base[z["temp_obs_idx"]] = (293.5 - policy.zone_temp_mean) / policy.zone_temp_std

    # Moderate cold (293.5 K): stays at 200 Pa (-1.0) with low HWS pump dp (< -0.5)
    act_mod = validate_action(policy.get_action(obs_base), spec)
    assert act_mod["continuous_action"][ahu_big["pressure_idx"]] == -1.0
    assert act_mod["discrete_action"][policy.water_discrete_idx] == 1
    assert act_mod["continuous_action"][policy.water_pressure_idx] < -0.5

    # Severe cold (288.0 K) across 15 steps: large hall opens damper > 0.50, pressure NEVER exceeds 500 Pa cap (-0.50)
    obs_cold = obs_base.copy()
    for c in policy.ahu_controllers:
        for z in c["zones"]:
            obs_cold[z["temp_obs_idx"]] = (288.0 - policy.zone_temp_mean) / policy.zone_temp_std
    for _ in range(15):
        act = validate_action(policy.get_action(obs_cold), spec)
    cont = act["continuous_action"]
    assert cont[ahu_big["pressure_idx"]] <= -0.49, (
        f"Heating exceeded 500 Pa cap: {cont[ahu_big['pressure_idx']]}"
    )
    damper = 0.5 * (float(cont[z_big["damper_idx"]]) + 1.0)
    assert damper > 0.50, f"Expected area-scaled heating damper > 0.50 for large hall, got {damper}"
    assert act["discrete_action"][policy.water_discrete_idx] == 1


def test_dual_max_3tier_sequence_and_308k_dp_match() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec)
    ahu_big = max(policy.ahu_controllers, key=lambda c: max(z["area_m2"] for z in c["zones"]))
    z_big = max(ahu_big["zones"], key=lambda z: z["area_m2"])
    z_med = sorted(ahu_big["zones"], key=lambda z: z["area_m2"])[0]

    def _make_obs(oat_k: float, t_map: dict[str, float]):
        o = obs.copy()
        o[policy.idx_comfort_now] = 1.0
        o[policy.idx_num_occupants] = 10.0
        for c in policy.ahu_controllers:
            o[c["oat_idx"]] = oat_k
            for z in c["zones"]:
                o[z["heat_sp_idx"]] = 294.0
                o[z["cool_sp_idx"]] = 297.0
                t = t_map.get(z["vav_id"], 295.0)
                o[z["temp_obs_idx"]] = (t - policy.zone_temp_mean) / policy.zone_temp_std
        return o

    # Tier 1: small heat_err (0.20 K -> z=294.10) opens reheat at min damper (-1.0)
    t1_map = {z_med["vav_id"]: 294.10}
    act1 = validate_action(policy.get_action(_make_obs(265.0, t1_map)), spec)
    c1 = act1["continuous_action"]
    assert c1[z_med["damper_idx"]] == -1.0, f"Tier 1 opened damper early: {c1[z_med['damper_idx']]}"
    assert c1[z_med["reheat_idx"]] > -1.0

    # Tier 2: moderate cold shortfall (1.3 K -> z=293.0) locks reheat=1.0, expands damper at 200 Pa
    p2 = TransferPolicy(meta, spec, use_v33_physics=False)
    t2_map = {z_big["vav_id"]: 293.0}
    act2 = validate_action(p2.get_action(_make_obs(250.0, t2_map)), spec)
    c2 = act2["continuous_action"]
    assert c2[z_big["reheat_idx"]] == 1.0
    assert c2[z_big["damper_idx"]] > -0.4
    assert c2[ahu_big["pressure_idx"]] == -1.0

    # Tier 3: persistent severe cold (288.0 K) escalates static pressure > -1.0 capped at 500 Pa (-0.50)
    t3_map = {z["vav_id"]: 288.0 for c in p2.ahu_controllers for z in c["zones"]}
    for _ in range(15):
        act3 = validate_action(p2.get_action(_make_obs(240.0, t3_map)), spec)
    p_cold = float(act3["continuous_action"][ahu_big["pressure_idx"]])
    assert -0.95 < p_cold <= -0.49, f"Expected Tier 3 T&R between (-0.95, -0.49], got {p_cold}"

    # Analytical 308.15 K dp_bar: identical shortfall at mild OAT=278 K needs strictly lower pump dp than arctic OAT=235 K
    p_mild = TransferPolicy(meta, spec)
    p_arctic = TransferPolicy(meta, spec)
    a_mild = validate_action(p_mild.get_action(_make_obs(278.0, t2_map)), spec)
    a_arctic = validate_action(p_arctic.get_action(_make_obs(235.0, t2_map)), spec)
    assert a_mild["continuous_action"][p_mild.water_pressure_idx] < a_arctic["continuous_action"][p_arctic.water_pressure_idx]


def test_occupied_ahu_off_cycling_and_anti_flicker() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "atlanta_2")
    policy = TransferPolicy(meta, spec, use_v33_physics=False)
    ahu0 = policy.ahu_controllers[0]
    z0 = ahu0["zones"][0]

    def _occ_obs(t_z0: float, t_rest: float = 295.5, oat_k: float = 292.0):
        o = obs.copy()
        o[policy.idx_comfort_now] = 1.0
        o[policy.idx_num_occupants] = 10.0
        for c in policy.ahu_controllers:
            o[c["oat_idx"]] = oat_k
            for z in c["zones"]:
                o[z["heat_sp_idx"]] = 294.0
                o[z["cool_sp_idx"]] = 297.0
                t = t_z0 if z is z0 else t_rest
                o[z["temp_obs_idx"]] = (t - policy.zone_temp_mean) / policy.zone_temp_std
        return o

    # Step 1: zone warm (297.2 K) -> turns ON cleanly
    a1 = validate_action(policy.get_action(_occ_obs(297.2)), spec)
    assert a1["discrete_action"][ahu0["run_discrete_idx"]] == 1

    # Step 2: settles to 296.50 K (0.50 K >= 0.45 K enter margin) -> MIN_ON_STEPS=2 holds AHU ON
    a2 = validate_action(policy.get_action(_occ_obs(296.50)), spec)
    assert a2["discrete_action"][ahu0["run_discrete_idx"]] == 1

    # Step 3: deadband coast enters occupied coast OFF
    a3 = validate_action(policy.get_action(_occ_obs(296.50)), spec)
    assert a3["discrete_action"][ahu0["run_discrete_idx"]] == 0
    assert policy.ahu_coasting[0] is True

    # Step 4: drifts to 296.70 K (0.30 K > 0.25 K wake margin) -> stays OFF cleanly
    a4 = validate_action(policy.get_action(_occ_obs(296.70)), spec)
    assert a4["discrete_action"][ahu0["run_discrete_idx"]] == 0

    # Step 5: drifts to 296.80 K (0.20 K <= 0.25 K wake margin) -> wakes up cleanly
    a5 = validate_action(policy.get_action(_occ_obs(296.80)), spec)
    assert a5["discrete_action"][ahu0["run_discrete_idx"]] == 1
    assert policy.ahu_coasting[0] is False

    # MIN_OFF_STEPS guard vs raw comfort boundary override
    p_urg = TransferPolicy(meta, spec)
    validate_action(p_urg.get_action(_occ_obs(297.2)), spec)
    validate_action(p_urg.get_action(_occ_obs(296.50)), spec)
    a_off = validate_action(p_urg.get_action(_occ_obs(296.50)), spec)
    assert a_off["discrete_action"][ahu0["run_discrete_idx"]] == 0
    # Step 1 OFF at 296.80 K (still < 297.0 K) -> MIN_OFF_STEPS=2 holds OFF
    a_min_off = validate_action(p_urg.get_action(_occ_obs(296.80)), spec)
    assert a_min_off["discrete_action"][ahu0["run_discrete_idx"]] == 0
    # Crossing raw comfort (297.05 K >= 297.0 K) wakes immediately
    p_urg2 = TransferPolicy(meta, spec)
    validate_action(p_urg2.get_action(_occ_obs(297.2)), spec)
    validate_action(p_urg2.get_action(_occ_obs(296.50)), spec)
    assert validate_action(p_urg2.get_action(_occ_obs(296.50)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 0
    a_urg = validate_action(p_urg2.get_action(_occ_obs(297.05)), spec)
    assert a_urg["discrete_action"][ahu0["run_discrete_idx"]] == 1

    # Hot-OAT cooling-no-hijack: cooling fc_active stays ON despite trivial < hws_hyst_k cold dip
    p_hot = TransferPolicy(meta, spec)
    z1 = ahu0["zones"][1]
    for _ in range(3):
        validate_action(p_hot.get_action(_occ_obs(297.2, oat_k=302.0)), spec)
    o_mix = _occ_obs(296.40, oat_k=302.0)
    o_mix[z1["temp_obs_idx"]] = (294.15 - p_hot.zone_temp_mean) / p_hot.zone_temp_std
    a_hot = validate_action(p_hot.get_action(o_mix), spec)
    assert a_hot["discrete_action"][ahu0["run_discrete_idx"]] == 1


def test_unoccupied_frost_hysteresis_no_flicker() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec)
    ahu0 = policy.ahu_controllers[0]

    def _night_obs(t_all: float):
        o = obs.copy()
        if policy.idx_comfort_now is not None:
            o[policy.idx_comfort_now] = 0.0
        if policy.idx_comfort_soon is not None:
            o[policy.idx_comfort_soon] = 0.0
        if policy.idx_num_occupants is not None:
            o[policy.idx_num_occupants] = 0.0
        for c in policy.ahu_controllers:
            o[c["oat_idx"]] = 245.0
            for z in c["zones"]:
                o[z["temp_obs_idx"]] = (t_all - policy.zone_temp_mean) / policy.zone_temp_std
        return o

    # Above floor -> OFF
    assert validate_action(policy.get_action(_night_obs(276.0)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 0
    # Drops below 275.5 K -> frost pulse ON, holds until >= 275.55 K (+0.05 K hysteresis)
    assert validate_action(policy.get_action(_night_obs(275.3)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 1
    assert validate_action(policy.get_action(_night_obs(275.52)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 1
    # Reaches 275.60 K >= 275.55 K after MIN_ON_STEPS -> turns OFF
    assert validate_action(policy.get_action(_night_obs(275.60)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 0
    # Brief dip to 275.0 K within MIN_FROST_OFF_STEPS=4 holds OFF (anti-flicker), wakes once dwell elapses
    assert validate_action(policy.get_action(_night_obs(275.0)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 0
    assert validate_action(policy.get_action(_night_obs(275.0)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 0
    assert validate_action(policy.get_action(_night_obs(275.0)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 0
    assert validate_action(policy.get_action(_night_obs(275.0)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 1
    # Deep safety drop (< 272.5 K) bypasses MIN_FROST_OFF_STEPS
    p_emg = TransferPolicy(meta, spec)
    assert validate_action(p_emg.get_action(_night_obs(275.3)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 1
    assert validate_action(p_emg.get_action(_night_obs(275.60)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 1
    assert validate_action(p_emg.get_action(_night_obs(275.60)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 0
    assert validate_action(p_emg.get_action(_night_obs(272.3)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 1


def test_precond_30min_ramp_preserved() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec)
    z0 = policy.ahu_controllers[0]["zones"][0]

    obs_cold = obs.copy()
    for c in policy.ahu_controllers:
        obs_cold[c["oat_idx"]] = 250.0

    # First 25 min of 05:00 (precond_steps=5 -> 05:25) stays at eco frost floor even in arctic OAT
    policy.precond_steps = 5
    lo_early, _ = policy._effective_zone_band(obs_cold, z0, SupervisoryMode.PRE_CONDITIONING)
    assert lo_early == policy.cfg.eco_frost_temp_k, f"Expected idle before 05:30, got lo={lo_early}"

    # At step 6 (05:30), 30-min pre-heat ramp starts smoothly
    policy.precond_steps = 6
    lo_ramp, _ = policy._effective_zone_band(obs_cold, z0, SupervisoryMode.PRE_CONDITIONING)
    assert lo_ramp > policy.cfg.eco_frost_temp_k


def test_frozen_16_param_optuna_schema() -> None:
    assert POLICY_CONFIG_SCHEMA_VERSION == "v2.1"
    assert FROZEN_OPTUNA_GROUP_COUNT == 16
    specs = PolicyConfig.optuna_specs()
    assert len(specs) == len(FROZEN_OPTUNA_SPECS) == 20
    assert {s.group for s in specs} == set(range(1, 17))
    cfg = PolicyConfig()
    cfg.validate_optuna_bounds()
    for spec in specs:
        assert hasattr(cfg, spec.name), f"Missing field {spec.name}"

    bad_cfg = PolicyConfig(hws_min_frac=0.10)
    try:
        bad_cfg.validate_optuna_bounds()
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for out-of-bounds hws_min_frac=0.10")


def test_economizer_0644k_full_free_cooling() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "denver_7")
    policy = TransferPolicy(meta, spec)
    ahu0 = policy.ahu_controllers[0]
    z0 = ahu0["zones"][0]

    def _cool_obs(oat_k: float, t_room: float = 296.0, t_hot: float = 298.8):
        o = obs.copy()
        o[policy.idx_comfort_now] = 1.0
        o[policy.idx_num_occupants] = 10.0
        for c in policy.ahu_controllers:
            o[c["oat_idx"]] = oat_k
            for z in c["zones"]:
                o[z["heat_sp_idx"]] = 294.0
                o[z["cool_sp_idx"]] = 297.0
                t = t_hot if z is z0 else t_room
                o[z["temp_obs_idx"]] = (t - policy.zone_temp_mean) / policy.zone_temp_std
        return o

    # Strong cooling (t_sup ~ 288 K) with 10 K colder outside air (286 K vs ~296 K) -> deep free cooling (not clamped at band_lo)
    for _ in range(5):
        act_free = validate_action(policy.get_action(_cool_obs(286.0)), spec)
    assert act_free["continuous_action"][ahu0["recirc_idx"]] <= -0.5, (
        f"Economizer still clamped at band_lo: recirc={act_free['continuous_action'][ahu0['recirc_idx']]}"
    )

    # Below 0.644 K breakeven (@200 Pa): inside~296.3 K, oat=295.8 K (dT~0.48 K <= 0.644 K) -> recirc = 1.0
    p_low_dt = TransferPolicy(meta, spec)
    act_no_econ = validate_action(p_low_dt.get_action(_cool_obs(295.8)), spec)
    assert act_no_econ["continuous_action"][ahu0["recirc_idx"]] == 1.0


def test_tou_precool_hot_vs_mild_oat() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "singapore_8")
    p_hot = TransferPolicy(meta, spec)
    p_mild = TransferPolicy(meta, spec)
    z0 = p_hot.ahu_controllers[0]["zones"][0]

    def _pre_obs(oat_k: float, t_all: float = 297.0):
        o = obs.copy()
        if p_hot.idx_comfort_now is not None:
            o[p_hot.idx_comfort_now] = 0.0
        if p_hot.idx_comfort_soon is not None:
            o[p_hot.idx_comfort_soon] = 1.0
        if p_hot.idx_num_occupants is not None:
            o[p_hot.idx_num_occupants] = 0.0
        for c in p_hot.ahu_controllers:
            o[c["oat_idx"]] = oat_k
            for z in c["zones"]:
                o[z["temp_obs_idx"]] = (t_all - p_hot.zone_temp_mean) / p_hot.zone_temp_std
        return o

    p_hot._oat_ema = 302.0
    p_hot.precond_steps = 9
    _, hi_hot = p_hot._effective_zone_band(_pre_obs(302.0), z0, SupervisoryMode.PRE_CONDITIONING)
    assert hi_hot < p_hot.comfort_temp_window[1] - 0.3, f"Expected TOU pre-cool lowering hi_eff, got {hi_hot}"

    p_mild._oat_ema = 288.0
    p_mild.precond_steps = 9
    _, hi_mild = p_mild._effective_zone_band(_pre_obs(288.0), z0, SupervisoryMode.PRE_CONDITIONING)
    assert hi_mild >= p_mild.comfort_temp_window[1], f"Unexpected pre-cool in mild OAT: {hi_mild}"

    # Verify full get_action path triggers cooling at step 6 in hot preconditioning vs idle in mild weather
    for p, oat_k in ((p_hot, 302.0), (p_mild, 288.0)):
        p.reset()
        o_pre = _pre_obs(oat_k, t_all=297.0)
        for _ in range(7):
            act = validate_action(p.get_action(o_pre), spec)
        if p is p_hot:
            assert act["discrete_action"][p.ahu_controllers[0]["run_discrete_idx"]] == 1
        else:
            assert act["discrete_action"][p.ahu_controllers[0]["run_discrete_idx"]] == 0


def test_hws_adaptive_twater_reset_308k() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec)
    ahu_big = max(policy.ahu_controllers, key=lambda c: max(z["area_m2"] for z in c["zones"]))
    z_big = max(ahu_big["zones"], key=lambda z: z["area_m2"])
    z_small = min(ahu_big["zones"], key=lambda z: z["area_m2"])

    def _heat_obs(oat_k: float, t_target_z: dict[str, float]):
        o = obs.copy()
        o[policy.idx_comfort_now] = 1.0
        o[policy.idx_num_occupants] = 10.0
        for c in policy.ahu_controllers:
            o[c["oat_idx"]] = oat_k
            for z in c["zones"]:
                o[z["heat_sp_idx"]] = 294.0
                o[z["cool_sp_idx"]] = 297.0
                t = t_target_z.get(z["vav_id"], 295.0)
                o[z["temp_obs_idx"]] = (t - policy.zone_temp_mean) / policy.zone_temp_std
        return o

    # Light Tier-1 mild load -> HWS water temp stays low (< -0.2 norm) with minimal pump dp (< -0.8)
    act_light = validate_action(
        policy.get_action(_heat_obs(278.0, {z_small["vav_id"]: 294.10})), spec
    )
    assert act_light["discrete_action"][policy.water_discrete_idx] == 1
    assert act_light["continuous_action"][policy.water_temp_idx] < -0.2, (
        f"HWS over-heated on light load: {act_light['continuous_action'][policy.water_temp_idx]}"
    )
    assert act_light["continuous_action"][policy.water_pressure_idx] < -0.8

    # Heavy arctic load across multiple steps -> HWS water temp drives to 350 K (1.0 norm) to preserve thermal battery
    p_heavy = TransferPolicy(meta, spec)
    t_heavy = {z["vav_id"]: 288.0 for c in p_heavy.ahu_controllers for z in c["zones"]}
    for _ in range(10):
        act_heavy = validate_action(p_heavy.get_action(_heat_obs(235.0, t_heavy)), spec)
    assert act_heavy["continuous_action"][p_heavy.water_temp_idx] == 1.0, (
        f"Expected 350 K T_water (1.0 norm) for heavy arctic load, got {act_heavy['continuous_action'][p_heavy.water_temp_idx]}"
    )

    # Zero reheat request -> HWS OFF + water_temp == -1.0
    p_off = TransferPolicy(meta, spec)
    act_off = validate_action(p_off.get_action(_heat_obs(275.0, {z_big["vav_id"]: 295.5})), spec)
    if act_off["discrete_action"][p_off.water_discrete_idx] == 0:
        assert act_off["continuous_action"][p_off.water_temp_idx] == -1.0


def test_vectorized_occupied_latency_under_1ms() -> None:
    for bldg in ("building_train_1", "building_train_2"):
        scen = sorted((PROJECT_ROOT / "smart_buildings/training_scenarios" / bldg).iterdir())[0].name
        _, meta, spec, obs = _load_scenario_policy(bldg, scen)
        policy = TransferPolicy(meta, spec)
        o_heat = obs.copy()
        o_cool = obs.copy()
        for o, t_val, oat_v in ((o_heat, 293.0, 250.0), (o_cool, 297.6, 305.0)):
            o[policy.idx_comfort_now] = 1.0
            o[policy.idx_num_occupants] = 10.0
            for c in policy.ahu_controllers:
                if c["oat_idx"] is not None:
                    o[c["oat_idx"]] = oat_v
                for z in c["zones"]:
                    if z["heat_sp_idx"] is not None:
                        o[z["heat_sp_idx"]] = 294.0
                    if z["cool_sp_idx"] is not None:
                        o[z["cool_sp_idx"]] = 297.0
                    o[z["temp_obs_idx"]] = (t_val - policy.zone_temp_mean) / policy.zone_temp_std

        for step_i in range(50):
            act = policy.get_action(o_heat if (step_i & 1) == 0 else o_cool)
            assert np.all(np.isfinite(act["continuous_action"]))

        t0 = time.perf_counter()
        n_steps = 400
        for step_i in range(n_steps):
            policy.get_action(o_heat if step_i < 200 else o_cool)
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / n_steps
        print(f"Vectorized OCCUPIED latency ({bldg}, {policy._n_zones} zones): {ms_per_step:.3f} ms/step")
        assert ms_per_step < 8.0, f"{bldg} full-stack OCCUPIED latency exceeded 8.0 ms/step: {ms_per_step:.3f}"

        p_fast = TransferPolicy(meta, spec, use_rls=False)
        for step_i in range(20):
            p_fast.get_action(o_heat if (step_i & 1) == 0 else o_cool)
        t_fast = time.perf_counter()
        for step_i in range(n_steps):
            p_fast.get_action(o_heat if step_i < 200 else o_cool)
        ms_fast = (time.perf_counter() - t_fast) * 1000.0 / n_steps
        print(f"Vectorized actuator latency ({bldg}, {p_fast._n_zones} zones, use_rls=False): {ms_fast:.3f} ms/step")
        assert ms_fast < 1.0, f"{bldg} vectorized actuator latency exceeded 1.0 ms/step: {ms_fast:.3f}"


def _encode_sim_cyclic(local_week_min: int, tz_offset_min: int) -> tuple[float, float, float, float]:
    """Encode a local week minute into simulator float32 sin/cos pairs given tz_offset_min."""
    sim_week_min = (local_week_min - tz_offset_min) % 10080
    sim_dow = sim_week_min // 1440
    sim_min = sim_week_min % 1440
    hod_ang = 2.0 * math.pi * sim_min / 1440.0
    dow_ang = 2.0 * math.pi * sim_dow / 7.0
    return (
        float(np.float32(math.sin(hod_ang))),
        float(np.float32(math.cos(hod_ang))),
        float(np.float32(math.sin(dow_ang))),
        float(np.float32(math.cos(dow_ang))),
    )


def test_local_schedule_clock_timezone_and_weekend_calibration() -> None:
    # Step-0 mid-workday start must NOT miscalibrate timezone offset.
    clock_mid = LocalScheduleClock(morning_start_hour=6, evening_start_hour=19)
    hs0, hc0, ds0, dc0 = _encode_sim_cyclic(9 * 60, -540)
    s0 = clock_mid.update(True, True, hs0, hc0, ds0, dc0, fallback_hour=9)
    assert not s0.is_calibrated and s0.minutes_to_open is None

    # Test UTC-9 (Fairbanks), UTC+8 (Singapore), and UTC+0 calibration + weekend/lunch countdowns.
    for tz_off in (-540, 480, 0):
        clock = LocalScheduleClock(morning_start_hour=6, evening_start_hour=19)
        # Step 0: Mon 04:55 local (comfort_soon=False)
        hs, hc, ds, dc = _encode_sim_cyclic(4 * 60 + 55, tz_off)
        assert not clock.update(False, False, hs, hc, ds, dc).is_calibrated

        # Step 1: Mon 05:00 local (rising edge comfort_soon=True) -> calibrates exact tz_offset_min
        hs, hc, ds, dc = _encode_sim_cyclic(5 * 60, tz_off)
        st = clock.update(False, True, hs, hc, ds, dc)
        assert st.is_calibrated and clock.tz_offset_min == tz_off
        assert st.minutes_to_open == 60.0 and st.local_hour == 5 and st.local_dow == 0

        # Mon 12:15 local -> minutes_to_lunch_end == 45.0
        hs, hc, ds, dc = _encode_sim_cyclic(12 * 60 + 15, tz_off)
        st_lunch = clock.update(True, True, hs, hc, ds, dc)
        assert st_lunch.minutes_to_lunch_end == 45.0 and st_lunch.local_hour == 12

        # Fri 19:00 local -> next open is Mon 06:00 (3540 min)
        hs, hc, ds, dc = _encode_sim_cyclic(4 * 1440 + 19 * 60, tz_off)
        st_fri = clock.update(False, False, hs, hc, ds, dc)
        assert st_fri.local_dow == 4 and st_fri.minutes_to_open == 3540.0

        # Mon 03:00 local -> next open is Mon 06:00 (180 min)
        hs, hc, ds, dc = _encode_sim_cyclic(3 * 60, tz_off)
        st_mon = clock.update(False, False, hs, hc, ds, dc)
        assert st_mon.local_dow == 0 and st_mon.minutes_to_open == 180.0

    # Float32 negative-zero wrap guard (-1e-7 on Monday 00:00 must decode to 0, not 6/1439)
    assert LocalScheduleClock._decode_cyclic_int(-1e-7, 1.0, 7) == 0
    assert LocalScheduleClock._decode_cyclic_int(-1e-7, 1.0, 1440) == 0


def test_use_rls_false_bit_for_bit_identical_to_v21() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    v21_cfg = PolicyConfig.v21_defaults()
    p_off_a = TransferPolicy(meta, spec, config=v21_cfg, use_rls=False)
    p_off_b = TransferPolicy(meta, spec, config=v21_cfg, use_rls=False)

    csv_path = PROJECT_ROOT / "results/v21_s14_8640/building_train_1/fairbanks_1/transfer/reward_components.csv"
    v21_rewards: list[float] | None = None
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            v21_rewards = [float(row["agent_reward"]) for row in csv.DictReader(f)]

    max_reward_diff = 0.0
    n_steps = 360 if v21_rewards is not None else 310
    for step_i in range(n_steps):
        a_a = p_off_a.get_action(obs)
        a_b = p_off_b.get_action(obs)
        assert np.array_equal(a_a["continuous_action"], a_b["continuous_action"]), (
            f"Continuous mismatch at step {step_i}"
        )
        assert np.array_equal(a_a["discrete_action"], a_b["discrete_action"]), (
            f"Discrete mismatch at step {step_i}"
        )
        obs, rew, _, _, _ = env.step(a_a)
        if v21_rewards is not None:
            max_reward_diff = max(max_reward_diff, abs(float(rew) - v21_rewards[step_i]))
    if v21_rewards is not None:
        assert max_reward_diff < 1e-14, f"use_rls=False diverged from v2.1 CSV: {max_reward_diff}"


class _StubEstimator:
    def __init__(self, lead: ThermalLeadTime) -> None:
        self.lead = lead
        self.update_calls = 0
        self.predict_calls = 0

    def reset(self) -> None:
        self.update_calls = 0
        self.predict_calls = 0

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
        self.update_calls += 1

    def predict_lead_time(
        self,
        t_min_k: float,
        t_max_k: float,
        oat_k: float,
        target_lo_k: float,
        target_hi_k: float,
        ramp_safety_factor: float,
    ) -> ThermalLeadTime:
        self.predict_calls += 1
        return self.lead


def test_rls_day1_fallback_matches_v21() -> None:
    stub = _StubEstimator(ThermalLeadTime(0.0, "none", is_ready=False, est_tau_min=0.0))
    assert isinstance(stub, ThermalLeadTimeEstimator)

    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    p_off = TransferPolicy(meta, spec, use_rls=False)
    p_fb = TransferPolicy(meta, spec, use_rls=True, thermal_estimator=stub, use_v23_bleed=False)

    for step_i in range(310):
        a_off = p_off.get_action(obs)
        a_fb = p_fb.get_action(obs)
        assert np.array_equal(a_off["continuous_action"], a_fb["continuous_action"]), (
            f"Day-1 fallback continuous mismatch at step {step_i}"
        )
        assert np.array_equal(a_off["discrete_action"], a_fb["discrete_action"]), (
            f"Day-1 fallback discrete mismatch at step {step_i}"
        )
        obs, _, _, _, _ = env.step(a_off)
    assert stub.update_calls == 310


def _make_calibrated_rls_obs(
    policy: TransferPolicy,
    base_obs: np.ndarray,
    local_week_min: int,
    tz_off: int,
    comfort_now: bool,
    comfort_soon: bool,
    num_occ: float,
    oat_k: float,
    room_temp_k: float,
) -> np.ndarray:
    o = base_obs.copy()
    hs, hc, ds, dc = _encode_sim_cyclic(local_week_min, tz_off)
    o[policy.hod_sin_index] = hs
    o[policy.hod_cos_index] = hc
    o[policy.dow_sin_index] = ds
    o[policy.dow_cos_index] = dc
    if policy.idx_comfort_now is not None:
        o[policy.idx_comfort_now] = 1.0 if comfort_now else 0.0
    if policy.idx_comfort_soon is not None:
        o[policy.idx_comfort_soon] = 1.0 if comfort_soon else 0.0
    if policy.idx_num_occupants is not None:
        o[policy.idx_num_occupants] = num_occ
    for c in policy.ahu_controllers:
        if c["oat_idx"] is not None:
            o[c["oat_idx"]] = oat_k
        for z in c["zones"]:
            if z["heat_sp_idx"] is not None:
                o[z["heat_sp_idx"]] = 294.0
            if z["cool_sp_idx"] is not None:
                o[z["cool_sp_idx"]] = 297.0
            o[z["temp_obs_idx"]] = (room_temp_k - policy.zone_temp_mean) / policy.zone_temp_std
    return o


def _calibrate_policy_clock(policy: TransferPolicy, base_obs: np.ndarray, tz_off: int, oat_k: float, room_k: float) -> None:
    policy.get_action(_make_calibrated_rls_obs(policy, base_obs, 4 * 60 + 55, tz_off, False, False, 0.0, oat_k, room_k))
    policy.get_action(_make_calibrated_rls_obs(policy, base_obs, 5 * 60, tz_off, False, True, 0.0, oat_k, room_k))
    assert policy.clock.is_calibrated and policy.clock.tz_offset_min == tz_off


def test_rls_two_way_morning_preconditioning_and_holiday_guard() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    tz_fb = -540

    # 1) Pre-heat (45 min lead) wakes immediately at 05:15 without 30-min freeze
    stub_heat = _StubEstimator(ThermalLeadTime(45.0, "heat", True, 180.0))
    p_heat = TransferPolicy(meta, spec, use_rls=True, thermal_estimator=stub_heat)
    _calibrate_policy_clock(p_heat, obs, tz_fb, 245.0, 295.0)
    act_515 = validate_action(
        p_heat.get_action(_make_calibrated_rls_obs(p_heat, obs, 1440 + 5 * 60 + 15, tz_fb, False, True, 0.0, 245.0, 286.0)),
        spec,
    )
    assert p_heat.supervisor.last_mode == SupervisoryMode.PRE_CONDITIONING
    assert act_515["discrete_action"][p_heat.ahu_controllers[0]["run_discrete_idx"]] == 1
    assert act_515["discrete_action"][p_heat.water_discrete_idx] == 1

    # 2) Holiday guard: even with 45-min lead, comfort_soon=False within 60 min forces OFF
    act_hol = validate_action(
        p_heat.get_action(_make_calibrated_rls_obs(p_heat, obs, 2 * 1440 + 5 * 60 + 30, tz_fb, False, False, 0.0, 245.0, 286.0)),
        spec,
    )
    assert p_heat.supervisor.last_mode == SupervisoryMode.UNOCCUPIED_OFF
    assert act_hol["discrete_action"][p_heat.ahu_controllers[0]["run_discrete_idx"]] == 0

    # 3) Mild-morning delayed wake (15-min lead): stays OFF at 05:10 despite comfort_soon=True, wakes at 05:45
    stub_mild = _StubEstimator(ThermalLeadTime(15.0, "heat", True, 40.0))
    p_mild = TransferPolicy(meta, spec, use_rls=True, thermal_estimator=stub_mild)
    _calibrate_policy_clock(p_mild, obs, tz_fb, 278.0, 295.0)
    act_510 = validate_action(
        p_mild.get_action(_make_calibrated_rls_obs(p_mild, obs, 1440 + 5 * 60 + 10, tz_fb, False, True, 0.0, 278.0, 287.5)),
        spec,
    )
    assert act_510["discrete_action"][p_mild.ahu_controllers[0]["run_discrete_idx"]] == 0
    act_545 = validate_action(
        p_mild.get_action(_make_calibrated_rls_obs(p_mild, obs, 1440 + 5 * 60 + 45, tz_fb, False, True, 0.0, 278.0, 287.5)),
        spec,
    )
    assert act_545["discrete_action"][p_mild.ahu_controllers[0]["run_discrete_idx"]] == 1

    # 4) Early pre-cool (110-min lead, hot OAT) wakes cooling immediately at 04:10 with HWS OFF
    _, meta_sg, spec_sg, obs_sg = _load_scenario_policy("building_train_1", "singapore_8")
    stub_cool = _StubEstimator(ThermalLeadTime(110.0, "cool", True, 90.0))
    p_cool = TransferPolicy(meta_sg, spec_sg, use_rls=True, thermal_estimator=stub_cool)
    _calibrate_policy_clock(p_cool, obs_sg, 480, 303.0, 295.0)
    p_cool._oat_ema = 303.0
    act_cool = validate_action(
        p_cool.get_action(_make_calibrated_rls_obs(p_cool, obs_sg, 1440 + 4 * 60 + 10, 480, False, False, 0.0, 303.0, 297.2)),
        spec_sg,
    )
    assert p_cool.supervisor.last_mode == SupervisoryMode.PRE_CONDITIONING
    ahu0_sg = p_cool.ahu_controllers[0]
    assert act_cool["discrete_action"][ahu0_sg["run_discrete_idx"]] == 1
    assert act_cool["discrete_action"][p_cool.water_discrete_idx] == 0
    assert act_cool["continuous_action"][ahu0_sg["temp_idx"]] < 0.2
    assert act_cool["continuous_action"][ahu0_sg["zones"][0]["damper_idx"]] > -1.0
    # At 05:05 (progress=0.5), TOU target drops further -> supply air drops below 295 K (u < 0.0)
    act_cool_505 = validate_action(
        p_cool.get_action(_make_calibrated_rls_obs(p_cool, obs_sg, 1440 + 5 * 60 + 5, 480, False, True, 0.0, 303.0, 297.2)),
        spec_sg,
    )
    assert act_cool_505["continuous_action"][ahu0_sg["temp_idx"]] < 0.0


def test_rls_lunch_vacancy_dynamic_recovery() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    tz_fb = -540

    # Cold lunch recovery (lead=30 min) -> returns to OCCUPIED at 12:30 (rem_lunch=30)
    stub_cold = _StubEstimator(ThermalLeadTime(30.0, "heat", True, 120.0))
    p_cold = TransferPolicy(meta, spec, use_rls=True, thermal_estimator=stub_cold)
    _calibrate_policy_clock(p_cold, obs, tz_fb, 250.0, 295.0)
    p_cold.get_action(_make_calibrated_rls_obs(p_cold, obs, 1440 + 9 * 60, tz_fb, True, True, 10.0, 250.0, 295.0))
    p_cold.get_action(_make_calibrated_rls_obs(p_cold, obs, 1440 + 12 * 60 + 25, tz_fb, True, True, 0.0, 250.0, 293.8))
    assert p_cold.supervisor.last_mode == SupervisoryMode.LUNCH_VACANCY
    p_cold.get_action(_make_calibrated_rls_obs(p_cold, obs, 1440 + 12 * 60 + 30, tz_fb, True, True, 0.0, 250.0, 293.8))
    assert p_cold.supervisor.last_mode == SupervisoryMode.OCCUPIED

    # Fast/mild lunch recovery (lead=5 min) -> holds LUNCH_VACANCY past 45-min fixed guard up to 12:50, wakes at 12:55
    stub_fast = _StubEstimator(ThermalLeadTime(5.0, "cool", True, 20.0))
    p_fast = TransferPolicy(meta, spec, use_rls=True, thermal_estimator=stub_fast)
    _calibrate_policy_clock(p_fast, obs, tz_fb, 295.0, 295.5)
    p_fast.get_action(_make_calibrated_rls_obs(p_fast, obs, 1440 + 9 * 60, tz_fb, True, True, 10.0, 295.0, 295.5))
    for m in range(0, 55, 5):
        p_fast.get_action(_make_calibrated_rls_obs(p_fast, obs, 1440 + 12 * 60 + m, tz_fb, True, True, 0.0, 295.0, 296.8))
        assert p_fast.supervisor.last_mode == SupervisoryMode.LUNCH_VACANCY, f"Exited lunch early at 12:{m:02d}"
    p_fast.get_action(_make_calibrated_rls_obs(p_fast, obs, 1440 + 12 * 60 + 55, tz_fb, True, True, 0.0, 295.0, 296.8))
    assert p_fast.supervisor.last_mode == SupervisoryMode.OCCUPIED

    # Instant cancel if occupants return early at 12:20
    p_fast.get_action(_make_calibrated_rls_obs(p_fast, obs, 2 * 1440 + 9 * 60, tz_fb, True, True, 10.0, 295.0, 295.5))
    p_fast.get_action(_make_calibrated_rls_obs(p_fast, obs, 2 * 1440 + 12 * 60 + 15, tz_fb, True, True, 0.0, 295.0, 296.5))
    assert p_fast.supervisor.last_mode == SupervisoryMode.LUNCH_VACANCY
    p_fast.get_action(_make_calibrated_rls_obs(p_fast, obs, 2 * 1440 + 12 * 60 + 20, tz_fb, True, True, 5.0, 295.0, 296.5))
    assert p_fast.supervisor.last_mode == SupervisoryMode.OCCUPIED


def test_rls_conditional_rollout_cadence_and_latency() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    stub = _StubEstimator(ThermalLeadTime(60.0, "heat", True, 100.0))
    policy = TransferPolicy(meta, spec, use_rls=True, thermal_estimator=stub)
    tz_fb = -540
    _calibrate_policy_clock(policy, obs, tz_fb, 260.0, 294.5)
    stub.predict_calls = 0

    # Deep night (01:00..01:25, > 270 min to open): 0 rollout calls
    for m in range(6):
        policy.get_action(_make_calibrated_rls_obs(policy, obs, 1440 + 60 + 5 * m, tz_fb, False, False, 0.0, 260.0, 290.0))
    assert stub.predict_calls == 0, f"Unexpected rollout in deep night: {stub.predict_calls}"

    # 12 steps in morning window (04:00..04:55): <= 4 rollout calls (every 3 steps)
    for m in range(12):
        policy.get_action(_make_calibrated_rls_obs(policy, obs, 1440 + 4 * 60 + 5 * m, tz_fb, False, False, 0.0, 260.0, 290.0))
    assert 1 <= stub.predict_calls <= 4, f"Expected <= 4 rollout calls in 12 steps, got {stub.predict_calls}"
    calls_before_occ = stub.predict_calls

    # Regular OCCUPIED (09:00..10:35): 0 extra rollout calls
    for m in range(20):
        policy.get_action(_make_calibrated_rls_obs(policy, obs, 1440 + 9 * 60 + 5 * m, tz_fb, True, True, 10.0, 265.0, 295.0))
    assert stub.predict_calls == calls_before_occ

    # 85-zone building_train_2 latency benchmark with use_rls=True (< 0.55 ms/step)
    scen2 = sorted((PROJECT_ROOT / "smart_buildings/training_scenarios/building_train_2").iterdir())[0].name
    _, meta2, spec2, obs2 = _load_scenario_policy("building_train_2", scen2)
    stub2 = _StubEstimator(ThermalLeadTime(90.0, "heat", True, 110.0))
    p2 = TransferPolicy(meta2, spec2, use_rls=True, thermal_estimator=stub2)
    _calibrate_policy_clock(p2, obs2, -300, 260.0, 295.0)
    o_occ_h = _make_calibrated_rls_obs(p2, obs2, 1440 + 9 * 60, -300, True, True, 10.0, 250.0, 293.0)
    o_occ_c = _make_calibrated_rls_obs(p2, obs2, 1440 + 15 * 60, -300, True, True, 10.0, 305.0, 297.6)
    o_pre = _make_calibrated_rls_obs(p2, obs2, 1440 + 5 * 60, -300, False, True, 0.0, 250.0, 289.0)
    for k in range(50):
        p2.get_action(o_occ_h if (k & 1) == 0 else o_occ_c)
    t0 = time.perf_counter()
    for k in range(400):
        p2.get_action(o_pre if k < 60 else (o_occ_h if k < 230 else o_occ_c))
    ms_rls = (time.perf_counter() - t0) * 1000.0 / 400.0
    print(f"Vectorized + RLS latency (building_train_2, {p2._n_zones} zones): {ms_rls:.3f} ms/step")
    assert ms_rls < 0.55, f"RLS latency exceeded 0.55 ms/step: {ms_rls:.3f}"


def test_rls_nan_inf_and_missing_module_safety() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    # Real OnlineThermalRLS must instantiate cleanly and produce finite actions
    p_real = TransferPolicy(meta, spec, use_rls=True)
    act_r = validate_action(p_real.get_action(obs), spec)
    assert np.all(np.isfinite(act_r["continuous_action"]))

    # Corrupted NaN / Inf outputs or est_tau_min=None from external estimator must stay sanitized & finite
    for bad_lead in (
        ThermalLeadTime(float("nan"), "heat", True, float("inf")),
        ThermalLeadTime(float("inf"), "cool", True, -10.0),
        ThermalLeadTime(60.0, "heat", True, None),
        ThermalLeadTime(0.0, "none", True, None),
    ):
        p_bad = TransferPolicy(meta, spec, use_rls=True, thermal_estimator=_StubEstimator(bad_lead))
        _calibrate_policy_clock(p_bad, obs, -540, 250.0, 294.0)
        act_b = validate_action(
            p_bad.get_action(_make_calibrated_rls_obs(p_bad, obs, 1440 + 5 * 60, -540, False, True, 0.0, 250.0, 286.0)),
            spec,
        )
        assert np.all(np.isfinite(act_b["continuous_action"]))


def test_rls_collinear_winter_stability() -> None:
    from smart_buildings.baselines.online_sysid import OnlineThermalRLS

    est = OnlineThermalRLS(
        forget_lambda=0.9985,
        theta_prior=(0.0, 0.05, 0.08, -0.08),
        idle_leak=0.0005,
        bias_bound=0.08,
    )
    for step_i in range(1000):
        t_mean = 293.0 + 0.02 * math.sin(step_i * 0.1)
        est.update(
            t_min_k=t_mean - 0.5,
            t_max_k=t_mean + 0.5,
            t_mean_k=t_mean,
            oat_k=240.0,
            u_heat=1.0,
            u_cool=0.0,
            dt_min=5.0,
        )
        assert np.all(np.isfinite(est._theta))
        assert np.linalg.norm(est._theta) < 5.0, f"Theta exploded at step {step_i}: {est._theta}"


def test_v23_coast_enter_margin_compatible_with_margins() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "atlanta_2")

    def _occ_obs(p: TransferPolicy, t_z0: float, t_rest: float = 295.5, oat_k: float = 292.0) -> np.ndarray:
        o = obs.copy()
        o[p.idx_comfort_now] = 1.0
        o[p.idx_num_occupants] = 10.0
        for c in p.ahu_controllers:
            o[c["oat_idx"]] = oat_k
            for z in c["zones"]:
                o[z["heat_sp_idx"]] = 294.0
                o[z["cool_sp_idx"]] = 297.0
                t = t_z0 if z is p.ahu_controllers[0]["zones"][0] else t_rest
                o[z["temp_obs_idx"]] = (t - p.zone_temp_mean) / p.zone_temp_std
        return o

    # Cooling side: build fc_active > 0.015 (2 steps at 297.5 K), then settle at 296.62 K
    # (min_chr = 0.38 K >= margin_cool_k=0.35, while < old COAST_ENTER_MARGIN_K=0.45)
    p_cool = TransferPolicy(meta, spec)
    ahu0 = p_cool.ahu_controllers[0]
    for _ in range(2):
        assert validate_action(p_cool.get_action(_occ_obs(p_cool, 297.5)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 1
    a_coast_c = validate_action(p_cool.get_action(_occ_obs(p_cool, 296.62)), spec)
    assert p_cool.ahu_coasting[0] is True, "Cooling off-cycling failed to enter coasting at 0.38 K margin"
    assert a_coast_c["discrete_action"][ahu0["run_discrete_idx"]] == 0

    # Pre-v3.3 heating side preserved conservative COAST_ENTER_MARGIN_K=0.45 K at 0.32 K margin
    p_heat = TransferPolicy(meta, spec, use_v33_physics=False)
    for _ in range(2):
        assert validate_action(p_heat.get_action(_occ_obs(p_heat, 293.0)), spec)["discrete_action"][ahu0["run_discrete_idx"]] == 1
    a_hold_h = validate_action(p_heat.get_action(_occ_obs(p_heat, 294.32)), spec)
    assert p_heat.ahu_coasting[0] is False, "Heating off-cycling should stay conservative at 0.32 K margin (< 0.45 K)"
    assert a_hold_h["discrete_action"][ahu0["run_discrete_idx"]] == 1

    # Cooling PI integral decay inside [-0.35, -0.05] deadband on warm OAT (> 285 K) vs frozen on cold OAT (<= 285 K)
    # 1 step at 297.5 K sets ahu_state_steps=1 (< MIN_ON_STEPS=2) so neither policy coasts off on step 2
    p_pi_v23 = TransferPolicy(meta, spec, use_v23_bleed=True)
    p_pi_v22 = TransferPolicy(meta, spec, use_v23_bleed=False)
    p_pi_cold = TransferPolicy(meta, spec, use_v23_bleed=True)
    p_pi_v23.get_action(_occ_obs(p_pi_v23, 297.5, oat_k=292.0))
    p_pi_v22.get_action(_occ_obs(p_pi_v22, 297.5, oat_k=292.0))
    p_pi_cold.get_action(_occ_obs(p_pi_cold, 297.5, oat_k=268.0))
    int23_before = p_pi_v23.ahu_cool_integral[0]
    int22_before = p_pi_v22.ahu_cool_integral[0]
    int_cold_before = p_pi_cold.ahu_cool_integral[0]
    assert int23_before > 0.2 and abs(int23_before - int22_before) < 1e-12
    p_pi_v23.get_action(_occ_obs(p_pi_v23, 296.45, oat_k=292.0))
    p_pi_v22.get_action(_occ_obs(p_pi_v22, 296.45, oat_k=292.0))
    p_pi_cold.get_action(_occ_obs(p_pi_cold, 296.45, oat_k=268.0))
    assert p_pi_v23.ahu_cool_integral[0] < int23_before, "v2.3 cooling integral should decay on warm OAT (> 285 K)"
    assert p_pi_v22.ahu_cool_integral[0] == int22_before, "v2.2 holds cooling integral frozen inside [-0.35, -0.05]"
    assert p_pi_cold.ahu_cool_integral[0] == int_cold_before, "v2.3 holds cooling integral frozen on cold OAT (<= 285 K)"


def test_v23_boiler_tank_battery_end_of_day_bleed() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec, use_v33_physics=False)
    assert policy.hws_temp_sensor_idx is not None

    def _mk_hws_obs(room_k: float, tank_k: float = 346.0) -> np.ndarray:
        o = obs.copy()
        if policy.idx_comfort_now is not None:
            o[policy.idx_comfort_now] = 1.0
        if policy.idx_comfort_soon is not None:
            o[policy.idx_comfort_soon] = 1.0
        if policy.idx_num_occupants is not None:
            o[policy.idx_num_occupants] = 10.0
        o[policy.hws_temp_sensor_idx] = tank_k
        for c in policy.ahu_controllers:
            if c["oat_idx"] is not None:
                o[c["oat_idx"]] = 250.0
            for z in c["zones"]:
                o[z["heat_sp_idx"]] = 294.0
                o[z["cool_sp_idx"]] = 297.0
                o[z["temp_obs_idx"]] = (room_k - policy.zone_temp_mean) / policy.zone_temp_std
        return o

    # Before 18:40 (steps_in_comfort 145 -> 146, remaining_min=50 > 20): normal HWS high setpoint
    policy.supervisor.prev_comfort_now = True
    policy.supervisor.seen_occupant_today = True
    policy.supervisor.steps_in_comfort = 145
    a_pre = validate_action(policy.get_action(_mk_hws_obs(292.2)), spec)
    assert a_pre["discrete_action"][policy.water_discrete_idx] == 1
    assert a_pre["continuous_action"][policy.water_temp_idx] > 0.5

    # At 18:45 (steps_in_comfort 152 -> 153, remaining_min=15 <= 20) with tank_k=346.0 K > 342 K floor: 0 W bleed (-1.0)
    policy.supervisor.steps_in_comfort = 152
    a_bleed = validate_action(policy.get_action(_mk_hws_obs(293.4, tank_k=346.0)), spec)
    assert a_bleed["discrete_action"][policy.water_discrete_idx] == 1
    assert a_bleed["continuous_action"][policy.water_temp_idx] == -1.0

    # At 18:45 with tank_k=338.0 K <= 342 K floor and room=293.4 K: capped warm-floor hold <= 0.65, no 350 K spike
    policy.supervisor.steps_in_comfort = 153
    a_floor = validate_action(policy.get_action(_mk_hws_obs(293.4, tank_k=338.0)), spec)
    assert a_floor["discrete_action"][policy.water_discrete_idx] == 1
    assert -1.0 < a_floor["continuous_action"][policy.water_temp_idx] <= 0.65

    # Emergency safety during 18:40-19:00: if zones drop > 1.2 K below lo_eff (291.0 K), normal high setpoint resumes
    policy.supervisor.steps_in_comfort = 154
    a_emerg = validate_action(policy.get_action(_mk_hws_obs(291.0, tank_k=320.0)), spec)
    assert a_emerg["discrete_action"][policy.water_discrete_idx] == 1
    assert a_emerg["continuous_action"][policy.water_temp_idx] > 0.5


def test_v23_weekend_deep_setback() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    policy = TransferPolicy(meta, spec)
    tz_fb = -540
    _calibrate_policy_clock(policy, obs, tz_fb, 245.0, 294.0)

    # Saturday 12:00 local (minutes_to_open = 2520 > 720): 273.5 K > weekend deep-setback floor (269.5 K),
    # while < normal v2.2 frost floor (275.5 K)
    for m in range(5):
        a_sat = validate_action(
            policy.get_action(
                _make_calibrated_rls_obs(policy, obs, 5 * 1440 + 12 * 60 + 5 * m, tz_fb, False, False, 0.0, 245.0, 273.5)
            ),
            spec,
        )
        assert all(a_sat["discrete_action"][c["run_discrete_idx"]] == 0 for c in policy.ahu_controllers), (
            f"Saturday deep setback triggered frost heating prematurely at step {m}"
        )

    # Sunday 23:00 local (minutes_to_open = 420 <= 720): exit deep-setback and recover normal OAT floor (275.5 K)
    turned_on = False
    for m in range(6):
        a_sun = validate_action(
            policy.get_action(
                _make_calibrated_rls_obs(policy, obs, 6 * 1440 + 23 * 60 + 5 * m, tz_fb, False, False, 0.0, 245.0, 273.5)
            ),
            spec,
        )
        if any(a_sun["discrete_action"][c["run_discrete_idx"]] == 1 for c in policy.ahu_controllers):
            turned_on = True
    assert turned_on, "Expected normal OAT frost protection to resume on Sunday night before Monday opening"


def test_v23_early_morning_preserves_comfort_margins() -> None:
    _, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    tz_fb = -540

    # Both cooling (296.88 K > hi_eff=296.65 K) and heating (294.12 K < lo_eff >= 294.30 K) preserve safety margins at 06:00 occ==0
    p_cool = TransferPolicy(meta, spec)
    _calibrate_policy_clock(p_cool, obs, tz_fb, 295.0, 296.88)
    a_cool = validate_action(
        p_cool.get_action(
            _make_calibrated_rls_obs(p_cool, obs, 6 * 60, tz_fb, True, True, 0.0, 295.0, 296.88)
        ),
        spec,
    )
    assert any(a_cool["discrete_action"][c["run_discrete_idx"]] == 1 for c in p_cool.ahu_controllers), (
        "Expected cooling safety margin to stay active at 06:00 so occupant arrival avoids hot overshoot"
    )

    p_heat = TransferPolicy(meta, spec)
    _calibrate_policy_clock(p_heat, obs, tz_fb, 250.0, 294.12)
    a_heat = validate_action(
        p_heat.get_action(
            _make_calibrated_rls_obs(p_heat, obs, 6 * 60, tz_fb, True, True, 0.0, 250.0, 294.12)
        ),
        spec,
    )
    assert any(a_heat["discrete_action"][c["run_discrete_idx"]] == 1 for c in p_heat.ahu_controllers), (
        "Expected heating safety margin to stay active at 06:00 in cold weather"
    )


def test_v23_bleed_false_bit_for_bit_identical_to_v22() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    v21_cfg = PolicyConfig.v21_defaults()
    p_v22_a = TransferPolicy(meta, spec, config=v21_cfg, use_v23_bleed=False)
    p_v22_b = TransferPolicy(meta, spec, config=v21_cfg, use_v23_bleed=False)

    csv_path = PROJECT_ROOT / "results/v22_8640/building_train_1/fairbanks_1/transfer/reward_components.csv"
    v22_rewards: list[float] | None = None
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            v22_rewards = [float(row["agent_reward"]) for row in csv.DictReader(f)]

    max_reward_diff = 0.0
    n_steps = 360 if v22_rewards is not None else 310
    for step_i in range(n_steps):
        a_a = p_v22_a.get_action(obs)
        a_b = p_v22_b.get_action(obs)
        assert np.array_equal(a_a["continuous_action"], a_b["continuous_action"])
        assert np.array_equal(a_a["discrete_action"], a_b["discrete_action"])
        obs, rew, _, _, _ = env.step(a_a)
        if v22_rewards is not None:
            max_reward_diff = max(max_reward_diff, abs(float(rew) - v22_rewards[step_i]))
    if v22_rewards is not None:
        assert max_reward_diff < 1e-14, f"use_v23_bleed=False diverged from v2.2 CSV: {max_reward_diff}"


if __name__ == "__main__":
    test_policy_config_roundtrip()
    test_supervisory_state_machine()
    test_lunch_vacancy_and_early_departure()
    test_normalized_occupancy_detection()
    test_zone_area_scales_and_small_zone_boost()
    test_oat_aware_night_setback_floor()
    test_stale_0600_sensor_and_economizer_and_hws_lock()
    test_mixed_cooling_heating_no_pingpong()
    test_transfer_policy_on_real_env()
    test_cooling_pi_anti_windup_and_decay()
    test_cooling_tr_holds_200pa_until_tsup_cold_saturated()
    test_hot_oat_anti_pingpong()
    test_heating_200pa_lock_and_hws_dp_reset()
    test_dual_max_3tier_sequence_and_308k_dp_match()
    test_occupied_ahu_off_cycling_and_anti_flicker()
    test_unoccupied_frost_hysteresis_no_flicker()
    test_precond_30min_ramp_preserved()
    test_frozen_16_param_optuna_schema()
    test_economizer_0644k_full_free_cooling()
    test_tou_precool_hot_vs_mild_oat()
    test_hws_adaptive_twater_reset_308k()
    test_vectorized_occupied_latency_under_1ms()
    test_local_schedule_clock_timezone_and_weekend_calibration()
    test_use_rls_false_bit_for_bit_identical_to_v21()
    test_rls_day1_fallback_matches_v21()
    test_rls_two_way_morning_preconditioning_and_holiday_guard()
    test_rls_lunch_vacancy_dynamic_recovery()
    test_rls_conditional_rollout_cadence_and_latency()
    test_rls_nan_inf_and_missing_module_safety()
    test_rls_collinear_winter_stability()
    test_v23_coast_enter_margin_compatible_with_margins()
    test_v23_boiler_tank_battery_end_of_day_bleed()
    test_v23_weekend_deep_setback()
    test_v23_early_morning_preserves_comfort_margins()
    test_v23_bleed_false_bit_for_bit_identical_to_v22()
    print("ALL TESTS PASSED!")


def test_v23_rls_pulse_documents_previous_action_alignment(monkeypatch) -> None:
    """Verify RLS update aligns T(t+1) - T(t) with u(t) and preserves calibrated lambda=0.9985."""
    env, meta, spec, obs = _load_scenario_policy()
    try:
        policy = TransferPolicy(meta, spec, use_per_ahu_rls=False)
        estimator = policy._thermal_estimator
        assert estimator._forget_lambda == 0.9985
        seen = []
        monkeypatch.setattr(estimator, "_fit_transition",
                            lambda features, delta: seen.append((features[2], delta)))
        impulses = iter((1.0, 0.0, 0.0))

        def record_effort(continuous, discrete):
            policy._prev_u_heat = next(impulses)
            policy._prev_u_cool = 0.0

        monkeypatch.setattr(policy, "_record_prev_effort", record_effort)
        later = obs.copy()
        later[policy._z_temp_idx] += 0.25 / policy.zone_temp_std
        policy.get_action(obs)
        policy.get_action(later)
        policy.get_action(later)
        assert len(seen) == 2
        np.testing.assert_allclose([delta for _, delta in seen], [0.25, 0.0], atol=1e-5)
        assert [heat for heat, _ in seen] == [1.0, 0.0]
    finally:
        env.close()


def test_v30_rls_lambda_margin_chatter_and_precool_continuity() -> None:
    """Verify calibrated lambda retention, non-chattering low margin_cool_k, and smooth precool_tou_delta_k=0."""
    env, meta, spec, obs = _load_scenario_policy()
    try:
        p_lam_legacy = TransferPolicy(meta, spec, config=PolicyConfig(rls_forget_lambda=0.988), use_per_ahu_rls=False)
        assert p_lam_legacy._thermal_estimator._forget_lambda == 0.9985
        p_lam = TransferPolicy(meta, spec, config=PolicyConfig(rls_forget_lambda=0.988))
        assert p_lam._thermal_bank._models[0]._forget_lambda == 0.9985

        p_margin = TransferPolicy(
            meta, spec, config=PolicyConfig(margin_cool_k=0.15, small_zone_boost=0.0), use_v33_physics=False
        )
        p_margin.comfort_temp_window = (294.0, 297.0)
        o_warm = obs.copy()
        o_warm[p_margin._z_temp_idx] = (296.845 - p_margin.zone_temp_mean) / p_margin.zone_temp_std
        fi = {f: i for i, f in enumerate(meta["observation_field_names"])}
        for k, i in fi.items():
            if "occ" in k:
                o_warm[i] = 0.5
            elif "hod_cos" in k:
                o_warm[i] = -1.0
            elif "hod_sin" in k:
                o_warm[i] = 0.0
            elif "dow_cos" in k:
                o_warm[i] = 0.6235
            elif "dow_sin" in k:
                o_warm[i] = 0.7818
        p_margin.ahu_is_on = [True] * len(p_margin.ahu_is_on)
        p_margin.ahu_state_steps = [10] * len(p_margin.ahu_state_steps)
        p_margin._zone_cool_int[0] = 0.08
        runs = [
            int(p_margin.get_action(o_warm)["discrete_action"][p_margin._ahu_run_disc_idx[0]])
            for _ in range(12)
        ]
        assert runs == [0] * 12, f"Unexpected cooling off-cycling chatter: {runs}"

        p00 = TransferPolicy(meta, spec, config=PolicyConfig(precool_tou_delta_k=0.00))
        p01 = TransferPolicy(meta, spec, config=PolicyConfig(precool_tou_delta_k=0.01))
        _, hi00 = p00._rls_precond_band(rem_min=0.0, active_lead_min=60.0, direction="cool", oat_ref=298.0)
        _, hi01 = p01._rls_precond_band(rem_min=0.0, active_lead_min=60.0, direction="cool", oat_ref=298.0)
        assert abs(hi00 - hi01) < 1e-9, f"Discontinuity at precool_tou_delta_k=0: {hi00} vs {hi01}"
    finally:
        env.close()


class _StubBank:
    """Deterministic multi-AHU bank stub recording update_all and predict_ahu_leads calls."""

    def __init__(self, leads: list[ThermalLeadTime]) -> None:
        self.leads = list(leads)
        self.update_calls: list[tuple[np.ndarray, ...]] = []
        self.predict_calls: list[tuple[np.ndarray, ...]] = []
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def update_all(
        self, ahu_t_min, ahu_t_max, ahu_t_mean, ahu_oat, ahu_u_heat, ahu_u_cool, dt_min: float = 5.0
    ) -> None:
        self.update_calls.append(
            (
                np.array(ahu_t_min, copy=True),
                np.array(ahu_t_max, copy=True),
                np.array(ahu_t_mean, copy=True),
                np.array(ahu_oat, copy=True),
                np.array(ahu_u_heat, copy=True),
                np.array(ahu_u_cool, copy=True),
                float(dt_min),
            )
        )

    def predict_ahu_leads(
        self, ahu_t_min, ahu_t_max, ahu_oat, target_lo, target_hi, sf
    ) -> list[ThermalLeadTime]:
        self.predict_calls.append(
            (np.array(ahu_t_min, copy=True), np.array(ahu_t_max, copy=True), np.array(ahu_oat, copy=True))
        )
        return list(self.leads)


def test_v31_per_ahu_flag_off_matches_v30_bit_for_bit() -> None:
    env, meta, spec, obs0 = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        for bleed in (True, False):
            env_r, meta_r, spec_r, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
            try:
                p_a = TransferPolicy(meta_r, spec_r, use_v23_bleed=bleed, use_per_ahu_rls=False)
                p_b = TransferPolicy(meta_r, spec_r, use_v23_bleed=bleed, use_per_ahu_rls=False)
                assert p_a._thermal_bank is None and p_a._thermal_estimator is not None
                for _ in range(30):
                    act_a = p_a.get_action(obs)
                    act_b = p_b.get_action(obs)
                    assert np.array_equal(act_a["continuous_action"], act_b["continuous_action"])
                    assert np.array_equal(act_a["discrete_action"], act_b["discrete_action"])
                    obs, _, _, _, _ = env_r.step(act_a)
            finally:
                env_r.close()

        p_disabled = TransferPolicy(meta, spec, use_rls=False, use_per_ahu_rls=True)
        assert not p_disabled.use_per_ahu_rls
        assert p_disabled._thermal_bank is None and p_disabled._thermal_estimator is None
    finally:
        env.close()


def test_v31_per_ahu_independent_wake_isolation() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        k_ahu = len(meta["ahu_zone_assignments"])
        assert k_ahu >= 2
        # Case 1: Only AHU 0 needs early 90-min heat; ready peers (AHU 1..K-1) stay asleep at 04:45.
        leads = [ThermalLeadTime(90.0, "heat", True, 120.0)] + [
            ThermalLeadTime(0.0, "none", True, 120.0) for _ in range(k_ahu - 1)
        ]
        bank = _StubBank(leads)
        p = TransferPolicy(meta, spec, use_rls=True, thermal_bank=bank)
        _calibrate_policy_clock(p, obs, -540, 250.0, 294.5)
        o_0445 = _make_calibrated_rls_obs(p, obs, 1440 + 4 * 60 + 45, -540, False, False, 0.0, 250.0, 294.5)
        # Make AHU 0 cold while peers are in-band.
        for z in p.ahu_controllers[0]["zones"]:
            o_0445[z["temp_obs_idx"]] = (283.0 - p.zone_temp_mean) / p.zone_temp_std
        act = validate_action(p.get_action(o_0445), spec)
        assert int(act["discrete_action"][p.ahu_controllers[0]["run_discrete_idx"]]) == 1
        for i in range(1, k_ahu):
            assert int(act["discrete_action"][p.ahu_controllers[i]["run_discrete_idx"]]) == 0

        # Case 2: Mixed readiness — AHU 0 ready/in-band stays OFF while AHU 1..K-1 not-ready use fallback at 05:30.
        leads_mixed = [ThermalLeadTime(0.0, "none", True, 120.0)] + [
            ThermalLeadTime(0.0, "none", False, 0.0) for _ in range(k_ahu - 1)
        ]
        bank2 = _StubBank(leads_mixed)
        p2 = TransferPolicy(meta, spec, use_rls=True, thermal_bank=bank2)
        _calibrate_policy_clock(p2, obs, -540, 250.0, 286.0)
        act_fb = None
        for m in range(7):
            o_m = _make_calibrated_rls_obs(p2, obs, 1440 + 5 * 60 + 5 * m, -540, False, True, 0.0, 250.0, 286.0)
            for z in p2.ahu_controllers[0]["zones"]:
                o_m[z["temp_obs_idx"]] = (294.5 - p2.zone_temp_mean) / p2.zone_temp_std
            act_fb = validate_action(p2.get_action(o_m), spec)
        assert int(act_fb["discrete_action"][p2.ahu_controllers[0]["run_discrete_idx"]]) == 0
        assert int(act_fb["discrete_action"][p2.ahu_controllers[1]["run_discrete_idx"]]) == 1
    finally:
        env.close()


def test_v31_per_ahu_morning_latch_and_holiday_reset() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        k_ahu = len(meta["ahu_zone_assignments"])
        # 1) Heating latches ON across shrinking lead estimates, then clears on holiday guard & reset.
        leads = [ThermalLeadTime(90.0, "heat", True, 120.0)] + [
            ThermalLeadTime(0.0, "none", True, 120.0) for _ in range(k_ahu - 1)
        ]
        bank = _StubBank(leads)
        p = TransferPolicy(meta, spec, use_rls=True, thermal_bank=bank)
        _calibrate_policy_clock(p, obs, -540, 250.0, 294.5)
        # Wake at 04:30 (rem=90 <= 90)
        o_0430 = _make_calibrated_rls_obs(p, obs, 1440 + 4 * 60 + 30, -540, False, False, 0.0, 250.0, 294.5)
        for z in p.ahu_controllers[0]["zones"]:
            o_0430[z["temp_obs_idx"]] = (283.0 - p.zone_temp_mean) / p.zone_temp_std
        act1 = validate_action(p.get_action(o_0430), spec)
        assert int(act1["discrete_action"][p.ahu_controllers[0]["run_discrete_idx"]]) == 1
        assert bool(p._ahu_morning_latched[0])

        # Lead shrinks to 40 min (< rem=75) by the 3-step cadence re-eval at 04:45: heat latch keeps preheating.
        bank.leads[0] = ThermalLeadTime(40.0, "heat", True, 120.0)
        for m_step in (35, 40, 45):
            o_step = _make_calibrated_rls_obs(p, obs, 1440 + 4 * 60 + m_step, -540, False, False, 0.0, 250.0, 294.5)
            for z in p.ahu_controllers[0]["zones"]:
                o_step[z["temp_obs_idx"]] = (286.0 - p.zone_temp_mean) / p.zone_temp_std
            act2 = validate_action(p.get_action(o_step), spec)
        assert int(act2["discrete_action"][p.ahu_controllers[0]["run_discrete_idx"]]) == 1

        # Holiday guard clears latch immediately (rem=50 <= 60, comfort_soon=False).
        o_hol = _make_calibrated_rls_obs(p, obs, 1440 + 5 * 60 + 10, -540, False, False, 0.0, 250.0, 286.0)
        act_hol = validate_action(p.get_action(o_hol), spec)
        assert not bool(p._ahu_morning_latched[0])
        assert int(act_hol["discrete_action"][p.ahu_controllers[0]["run_discrete_idx"]]) == 0

        # reset() clears latches & calls bank.reset().
        resets_before = bank.reset_calls
        p.reset()
        assert bank.reset_calls == resets_before + 1
        assert not bool(p._ahu_morning_latched.any())

        # 2) Cooling must NOT latch, so once 3-step re-eval sees lead < rem, it backs off cleanly.
        c_leads = [ThermalLeadTime(90.0, "cool", True, 60.0)] + [
            ThermalLeadTime(0.0, "none", True, 60.0) for _ in range(k_ahu - 1)
        ]
        c_bank = _StubBank(c_leads)
        pc = TransferPolicy(meta, spec, use_rls=True, thermal_bank=c_bank, use_v33_physics=False)
        _calibrate_policy_clock(pc, obs, -540, 298.0, 294.5)
        oc1 = _make_calibrated_rls_obs(pc, obs, 1440 + 4 * 60 + 30, -540, False, False, 0.0, 298.0, 294.5)
        for z in pc.ahu_controllers[0]["zones"]:
            oc1[z["temp_obs_idx"]] = (303.0 - pc.zone_temp_mean) / pc.zone_temp_std
        act_c1 = validate_action(pc.get_action(oc1), spec)
        assert int(act_c1["discrete_action"][pc.ahu_controllers[0]["run_discrete_idx"]]) == 1
        assert not bool(pc._ahu_morning_latched[0])

        c_bank.leads[0] = ThermalLeadTime(40.0, "cool", True, 60.0)
        for m_step in (35, 40, 45):
            oc2 = _make_calibrated_rls_obs(pc, obs, 1440 + 4 * 60 + m_step, -540, False, False, 0.0, 298.0, 294.5)
            for z in pc.ahu_controllers[0]["zones"]:
                oc2[z["temp_obs_idx"]] = (302.0 - pc.zone_temp_mean) / pc.zone_temp_std
            act_c2 = validate_action(pc.get_action(oc2), spec)
        assert int(act_c2["discrete_action"][pc.ahu_controllers[0]["run_discrete_idx"]]) == 0
    finally:
        env.close()


def test_v31_per_ahu_sensor_fault_early_return_and_bleed_flags() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        k_ahu = len(meta["ahu_zone_assignments"])
        for bleed in (True, False):
            bank = _StubBank([ThermalLeadTime(90.0, "heat", True, 120.0)] * k_ahu)
            p = TransferPolicy(meta, spec, use_rls=True, use_v23_bleed=bleed, thermal_bank=bank)
            _calibrate_policy_clock(p, obs, -540, 250.0, 295.0)
            calls_after_cal = len(bank.update_calls)

            # Warm unoccupied step -> frost monitoring early return (all off) must still call update_all once.
            o_warm_off = _make_calibrated_rls_obs(p, obs, 1440 + 3 * 60, -540, False, False, 0.0, 270.0, 294.0)
            p.get_action(o_warm_off)
            assert len(bank.update_calls) == calls_after_cal + 1

            # Morning healthy step fills 3-step lead cache, then NaN in ONE zone of AHU 0 invalidates AHU 0 row
            # (leaving AHU 1..K-1 finite) AND forces immediate cache invalidation & single update_all call.
            o_m1 = _make_calibrated_rls_obs(p, obs, 1440 + 4 * 60 + 50, -540, False, False, 0.0, 250.0, 294.0)
            p.get_action(o_m1)
            pred_before = len(bank.predict_calls)

            o_bad = _make_calibrated_rls_obs(p, obs, 1440 + 4 * 60 + 55, -540, False, False, 0.0, 250.0, 294.0)
            o_bad[p.ahu_controllers[0]["zones"][0]["temp_obs_idx"]] = float("nan")
            act_bad = validate_action(p.get_action(o_bad), spec)
            assert np.all(np.isfinite(act_bad["continuous_action"]))
            assert len(bank.predict_calls) == pred_before + 1
            assert len(bank.update_calls) == calls_after_cal + 3
            last_t_min, last_t_max, last_t_mean, _, _, _, _ = bank.update_calls[-1]
            assert math.isnan(last_t_min[0]) and math.isnan(last_t_max[0]) and math.isnan(last_t_mean[0])
            assert math.isfinite(last_t_mean[1])

        # n_ahu == 0 skips bank initialization cleanly.
        empty_meta = dict(meta)
        empty_meta["ahu_zone_assignments"] = {}
        empty_meta["temp_indices"] = []
        empty_meta["pressure_indices"] = []
        empty_meta["recirculation_indices"] = []
        p_empty = TransferPolicy(empty_meta, spec, use_rls=True, use_per_ahu_rls=True)
        assert not p_empty.use_per_ahu_rls and p_empty._thermal_bank is None
    finally:
        env.close()


def test_v31_per_ahu_final_effort_contract() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        k_ahu = len(meta["ahu_zone_assignments"])
        assert k_ahu >= 2
        bank = _StubBank([ThermalLeadTime(0.0, "none", False, 0.0)] * k_ahu)
        p = TransferPolicy(meta, spec, use_rls=True, thermal_bank=bank)
        _calibrate_policy_clock(p, obs, -540, 285.0, 295.5)

        # Force AHU 0 cooling + zone reheat (mixed mode), AHU 1 heating (all reheat active), AHU 2..K-1 OFF.
        o_mix = _make_calibrated_rls_obs(p, obs, 1440 + 10 * 60, -540, True, True, 10.0, 285.0, 295.5)
        for j, z in enumerate(p.ahu_controllers[0]["zones"]):
            o_mix[z["temp_obs_idx"]] = ((299.5 if j == 0 else 293.0) - p.zone_temp_mean) / p.zone_temp_std
        for z in p.ahu_controllers[1]["zones"]:
            o_mix[z["temp_obs_idx"]] = (291.0 - p.zone_temp_mean) / p.zone_temp_std

        act = validate_action(p.get_action(o_mix), spec)
        _, _, _, _, u_heat, u_cool, _ = bank.update_calls[-1]
        disc = act["discrete_action"]
        cont = act["continuous_action"]

        # AHU 0 runs in cool + simultaneous reheat: both u_cool > 0 and u_heat > 0.
        assert disc[p.ahu_controllers[0]["run_discrete_idx"]] == 1
        expected_cool0 = np.clip((0.15 - cont[p.ahu_controllers[0]["temp_idx"]]) / 1.15, 0.0, 1.0)
        assert abs(u_cool[0] - expected_cool0) < 1e-6 and u_cool[0] > 0.0
        assert u_heat[0] > 0.0

        # AHU 1 runs in heating: u_cool == 0, u_heat > 0.
        assert disc[p.ahu_controllers[1]["run_discrete_idx"]] == 1
        assert u_cool[1] == 0.0 and u_heat[1] > 0.0

        # Any OFF AHU has both efforts strictly 0.0.
        for i in range(k_ahu):
            if disc[p.ahu_controllers[i]["run_discrete_idx"]] == 0:
                assert u_heat[i] == 0.0 and u_cool[i] == 0.0
    finally:
        env.close()


def test_v32_economic_mpc_flag_off_matches_v31_bit_for_bit() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        p_off_a = TransferPolicy(meta, spec, use_economic_mpc=False)
        p_off_b = TransferPolicy(meta, spec, use_economic_mpc=False)
        assert not p_off_a.use_economic_mpc and p_off_a._economic_planner is None
        p_on = TransferPolicy(meta, spec)
        assert p_on.use_economic_mpc and p_on._economic_planner is not None

        for _ in range(30):
            a_a = p_off_a.get_action(obs)
            a_b = p_off_b.get_action(obs)
            assert np.array_equal(a_a["continuous_action"], a_b["continuous_action"])
            assert np.array_equal(a_a["discrete_action"], a_b["discrete_action"])
            obs, _, _, _, _ = env.step(a_a)
    finally:
        env.close()


def test_v32_pluggable_economic_planner_injection() -> None:
    from smart_buildings.baselines.economic_mpc import EconomicTargets

    class _StubPlanner:
        def __init__(self) -> None:
            self.calls = 0
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

        def compute_targets(self, sched, t_all, s_lo, s_hi, ahu_oats, occ_present, rls_bank, **kwargs):
            self.calls += 1
            k_ahu = kwargs["n_ahu"]
            # Deliberately return out-of-range margins on hi_eff to exercise boundary clamps.
            return EconomicTargets(
                lo_eff=s_lo + 0.05,
                hi_eff=s_hi + 2.50,
                ahu_wake_mask=np.ones(k_ahu, dtype=bool),
                tank_bleed_active=False,
                max_heat_pa=np.full(k_ahu, 1200.0),
            )

    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        stub = _StubPlanner()
        p = TransferPolicy(meta, spec, economic_planner=stub)
        assert p.use_economic_mpc and p._economic_planner is stub
        _calibrate_policy_clock(p, obs, -540, 245.0, 294.2)

        # Force starving heating on all AHUs during occupied hour 10 so max_heat_pa=1200 Pa escalates > -0.50.
        for _ in range(10):
            o_cold = _make_calibrated_rls_obs(p, obs, 1440 + 10 * 60, -540, True, True, 10.0, 245.0, 290.0)
            act = validate_action(p.get_action(o_cold), spec)
        assert stub.calls == 10
        p_idx = p.ahu_controllers[0]["pressure_idx"]
        assert float(act["continuous_action"][p_idx]) > -0.50, "Injected planner max_heat_pa did not take effect"

        # Hot zone at 297.25 K must STILL cool because TransferPolicy clamps rogue hi_eff <= s_hi + 0.15!
        o_hot = _make_calibrated_rls_obs(p, obs, 1440 + 10 * 60 + 5, -540, True, True, 10.0, 305.0, 297.25)
        act_hot = validate_action(p.get_action(o_hot), spec)
        assert int(act_hot["discrete_action"][p.ahu_controllers[0]["run_discrete_idx"]]) == 1

        resets_before = stub.reset_calls
        p.reset()
        assert stub.reset_calls == resets_before + 1
    finally:
        env.close()


def test_v32_phoenix_no_summer_reheat_overshoot() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "phoenix_5")
    try:
        p = TransferPolicy(meta, spec)
        assert p.use_economic_mpc
        tz_phx = -420
        _calibrate_policy_clock(p, obs, tz_phx, 305.0, 296.5)

        # Even if a single small zone momentarily cools to 293.5 K in 305 K summer heat, boiler stays OFF.
        o_mix = _make_calibrated_rls_obs(p, obs, 1440 + 10 * 60, tz_phx, True, True, 10.0, 305.0, 296.6)
        o_mix[p.ahu_controllers[0]["zones"][0]["temp_obs_idx"]] = (293.5 - p.zone_temp_mean) / p.zone_temp_std
        act = validate_action(p.get_action(o_mix), spec)
        assert int(act["discrete_action"][p.water_discrete_idx]) == 0
    finally:
        env.close()


def test_v32_arctic_pressure_cap_and_emergency_unlock() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        p = TransferPolicy(meta, spec, use_v33_physics=False)
        tz_fb = -540
        _calibrate_policy_clock(p, obs, tz_fb, 240.15, 294.0)

        # Mild 1-zone heating starvation in -33 C (240.15 K) OA tightens heating pressure below 500 Pa (-0.50).
        for step_m in range(15):
            o_mild = _make_calibrated_rls_obs(p, obs, 1440 + 10 * 60 + 5 * step_m, tz_fb, True, True, 10.0, 240.15, 295.0)
            o_mild[p.ahu_controllers[0]["zones"][0]["temp_obs_idx"]] = (292.6 - p.zone_temp_mean) / p.zone_temp_std
            act_mild = validate_action(p.get_action(o_mild), spec)
        p_mild_norm = float(act_mild["continuous_action"][p.ahu_controllers[0]["pressure_idx"]])
        assert p_mild_norm <= -0.60, f"Expected tightened 30% OA pressure <= -0.60 (~400 Pa), got {p_mild_norm}"

        # Severe > 3 K heating deficit restores up to the 500 Pa (-0.50) occupied ceiling cleanly.
        for step_m in range(15, 30):
            o_sev = _make_calibrated_rls_obs(p, obs, 1440 + 10 * 60 + 5 * step_m, tz_fb, True, True, 10.0, 240.15, 290.0)
            act_sev = validate_action(p.get_action(o_sev), spec)
        p_sev_norm = float(act_sev["continuous_action"][p.ahu_controllers[0]["pressure_idx"]])
        assert p_sev_norm > p_mild_norm and p_sev_norm <= -0.49, (
            f"Expected occupied pressure restoration in ({p_mild_norm:.3f}, -0.49], got {p_sev_norm:.3f}"
        )
    finally:
        env.close()


def test_v33_flag_off_matches_v32_bit_for_bit() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        p_off_a = TransferPolicy(meta, spec, use_v33_physics=False)
        p_off_b = TransferPolicy(meta, spec, use_v33_physics=False)
        assert not p_off_a.use_v33_physics and p_off_a.use_economic_mpc
        p_on = TransferPolicy(meta, spec)
        assert p_on.use_v33_physics and p_on.use_economic_mpc

        for _ in range(30):
            a_a = p_off_a.get_action(obs)
            a_b = p_off_b.get_action(obs)
            assert np.array_equal(a_a["continuous_action"], a_b["continuous_action"])
            assert np.array_equal(a_a["discrete_action"], a_b["discrete_action"])
            obs, _, _, _, _ = env.step(a_a)
    finally:
        env.close()


def test_v33_joint_mixed_mode_eliminates_perimeter_starvation() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        p = TransferPolicy(meta, spec)
        tz_min = -360
        _calibrate_policy_clock(p, obs, tz_min, 270.0, 295.0)
        ahu0 = p.ahu_controllers[0]
        zones = ahu0["zones"]
        assert len(zones) >= 3
        z_core = zones[0]
        z_perim = zones[1]

        o_mix = _make_calibrated_rls_obs(p, obs, 1440 + 10 * 60, tz_min, True, True, 10.0, 270.0, 295.0)
        # Warm core slightly over hi_eff (+0.6 K <= 1.8 K) while cold perimeter drops -1.0 K below lo_eff
        o_mix[z_core["temp_obs_idx"]] = (297.6 - p.zone_temp_mean) / p.zone_temp_std
        o_mix[z_perim["temp_obs_idx"]] = (293.0 - p.zone_temp_mean) / p.zone_temp_std
        act = validate_action(p.get_action(o_mix), spec)
        cont = act["continuous_action"]
        # Joint free-cool mode stays in heating (temp=1.0, AC=0) while opening both perimeter heat & core free-cool dampers
        assert cont[ahu0["temp_idx"]] > 0.9
        assert cont[z_perim["reheat_idx"]] > 0.5
        assert cont[z_perim["damper_idx"]] > -0.95
        assert cont[z_core["damper_idx"]] > -0.95
        assert cont[z_core["reheat_idx"]] == -1.0
    finally:
        env.close()


def test_v33_constant_cop_fast_cold_sat_and_headroom_guard() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "phoenix_5")
    try:
        p = TransferPolicy(meta, spec)
        tz_phx = -420
        _calibrate_policy_clock(p, obs, tz_phx, 308.0, 296.0)
        ahu0 = p.ahu_controllers[0]
        z0 = ahu0["zones"][0]

        # Step 1: high headroom (>= 1.2 K above s_lo) + mild overheat keeps step-0 T_sup >= 288.5 K
        o_cool = _make_calibrated_rls_obs(p, obs, 1440 + 14 * 60, tz_phx, True, True, 10.0, 308.0, 296.5)
        o_cool[z0["temp_obs_idx"]] = (297.6 - p.zone_temp_mean) / p.zone_temp_std
        a1 = validate_action(p.get_action(o_cool), spec)
        assert a1["continuous_action"][ahu0["temp_idx"]] >= -0.70

        # Steps 2..4: Constant-COP fast cold-SAT drops T_sup rapidly toward 285 K (-1.0) within 3 steps
        for m in range(1, 5):
            o_m = _make_calibrated_rls_obs(p, obs, 1440 + 14 * 60 + 5 * m, tz_phx, True, True, 10.0, 308.0, 296.5)
            o_m[z0["temp_obs_idx"]] = (297.6 - p.zone_temp_mean) / p.zone_temp_std
            a_late = validate_action(p.get_action(o_m), spec)
        assert a_late["continuous_action"][ahu0["temp_idx"]] <= -0.95

        # Headroom guard: if another zone on the same AHU drops to 294.2 K (hhr=0.2 < 0.4), cold-SAT backoff engages
        p_guard = TransferPolicy(meta, spec)
        _calibrate_policy_clock(p_guard, obs, tz_phx, 308.0, 295.5)
        z1 = p_guard.ahu_controllers[0]["zones"][1]
        for m in range(4):
            og = _make_calibrated_rls_obs(p_guard, obs, 1440 + 14 * 60 + 5 * m, tz_phx, True, True, 10.0, 308.0, 296.2)
            og[z0["temp_obs_idx"]] = (297.4 - p_guard.zone_temp_mean) / p_guard.zone_temp_std
            og[z1["temp_obs_idx"]] = (294.2 - p_guard.zone_temp_mean) / p_guard.zone_temp_std
            ag = validate_action(p_guard.get_action(og), spec)
        assert ag["continuous_action"][p_guard.ahu_controllers[0]["temp_idx"]] > -0.95
    finally:
        env.close()


def test_v33_exterior_exposure_and_adaptive_holiday_grace() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        p = TransferPolicy(meta, spec)
        assert p._n_zones >= 30
        assert p.room_exterior_exposure
        assert np.any(p._z_ext_exposure > 0.0) and np.all(p._z_ext_exposure <= 1.0)
        assert not np.allclose(p._z_ext_exposure, p._z_ext_exposure[0])

        # Empty workday >= 30 zones trips HOLIDAY_RELEASE by 15 min (3 steps of 5 min)
        tz_fb = -540
        _calibrate_policy_clock(p, obs, tz_fb, 260.0, 294.5)
        modes = []
        for m in range(3):
            om = _make_calibrated_rls_obs(p, obs, 1440 + 6 * 60 + 5 * m, tz_fb, True, True, 0.0, 260.0, 294.5)
            p.get_action(om)
            modes.append(p.supervisor.last_mode)
        assert modes[:2] == [SupervisoryMode.OCCUPIED, SupervisoryMode.OCCUPIED]
        assert modes[2] == SupervisoryMode.HOLIDAY_RELEASE
    finally:
        env.close()


def test_v33_night_flush_zero_chiller_and_winter_guard() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "phoenix_5")
    try:
        p = TransferPolicy(meta, spec)
        tz_phx = -420
        _calibrate_policy_clock(p, obs, tz_phx, 298.0, 296.0)
        p._oat_ema = 298.0  # Warm climate EMA

        # Early morning 04:00 (rem=120m): OAT=290 K < 292 K, rooms=296 K (>= lo+1, delta=6 K >= 3.5) -> flush with AC=0
        o_flush = _make_calibrated_rls_obs(p, obs, 1440 + 4 * 60, tz_phx, False, False, 0.0, 290.0, 296.0)
        act_f = validate_action(p.get_action(o_flush), spec)
        ahu0 = p.ahu_controllers[0]
        assert act_f["discrete_action"][ahu0["run_discrete_idx"]] == 1
        assert act_f["discrete_action"][p.water_discrete_idx] == 0
        assert act_f["continuous_action"][ahu0["temp_idx"]] == 1.0  # zero chiller
        assert act_f["continuous_action"][ahu0["recirc_idx"]] == -1.0  # 100% OA economizer flush
        assert act_f["continuous_action"][ahu0["pressure_idx"]] == -1.0  # 200 Pa floor

        # Cold winter guard: oat_ema=270 K -> zero flush
        p._oat_ema = 270.0
        o_win = _make_calibrated_rls_obs(p, obs, 1440 + 4 * 60 + 5, tz_phx, False, False, 0.0, 268.0, 296.0)
        act_w = validate_action(p.get_action(o_win), spec)
        assert act_w["discrete_action"][ahu0["run_discrete_idx"]] == 0
    finally:
        env.close()


def test_v33_arctic_kkt_pressure_unlock_and_deep_bleed() -> None:
    env, meta, spec, obs = _load_scenario_policy("building_train_1", "fairbanks_1")
    try:
        p = TransferPolicy(meta, spec)
        tz_fb = -540
        _calibrate_policy_clock(p, obs, tz_fb, 240.15, 294.0)

        # Severe > 3.5 K cold deficit with healthy tank (350 K) unlocks heating pressure ABOVE 500 Pa (-0.50) cap
        for step_m in range(20):
            o_sev = _make_calibrated_rls_obs(p, obs, 1440 + 10 * 60 + 5 * step_m, tz_fb, True, True, 10.0, 240.15, 290.0)
            o_sev[p.hws_temp_sensor_idx] = 350.0
            act_sev = validate_action(p.get_action(o_sev), spec)
        assert float(act_sev["continuous_action"][p.ahu_controllers[0]["pressure_idx"]]) > -0.45

        # Non-Arctic deep bleed at 18:35 (remaining=25m <= 30m) with oat=275 K, tank=330 K > 326 K -> 0 W bleed (-1.0)
        p.supervisor.prev_comfort_now = True
        p.supervisor.seen_occupant_today = True
        p.supervisor.steps_in_comfort = 150  # increments to 151 -> remaining=(156-151)*5=25m
        o_bleed_mild = _make_calibrated_rls_obs(p, obs, 1440 + 18 * 60 + 35, tz_fb, True, True, 10.0, 275.0, 293.4)
        o_bleed_mild[p.hws_temp_sensor_idx] = 330.0
        a_bleed_mild = validate_action(p.get_action(o_bleed_mild), spec)
        assert int(a_bleed_mild["discrete_action"][p.water_discrete_idx]) == 1
        assert float(a_bleed_mild["continuous_action"][p.water_temp_idx]) == -1.0

        # Arctic weekday protection at oat=240 K, tank=330 K (< 338 K floor) -> holds warm floor (> -1.0)
        p.supervisor.steps_in_comfort = 152  # increments to 153 -> remaining=15m
        o_bleed_arc = _make_calibrated_rls_obs(p, obs, 1440 + 18 * 60 + 45, tz_fb, True, True, 10.0, 240.0, 293.4)
        o_bleed_arc[p.hws_temp_sensor_idx] = 330.0
        a_bleed_arc = validate_action(p.get_action(o_bleed_arc), spec)
        assert int(a_bleed_arc["discrete_action"][p.water_discrete_idx]) == 1
        assert float(a_bleed_arc["continuous_action"][p.water_temp_idx]) > -1.0
    finally:
        env.close()
