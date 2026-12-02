"""Unit and environment integration tests for PolicyConfig, SupervisoryStateMachine, and TransferPolicy."""

from __future__ import annotations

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
    POLICY_CONFIG_SCHEMA_VERSION,
    PolicyConfig,
    SupervisoryMode,
    SupervisoryStateMachine,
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
    policy = TransferPolicy(meta, spec)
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
    p2 = TransferPolicy(meta, spec)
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
    policy = TransferPolicy(meta, spec)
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
        assert ms_per_step < 0.6, f"{bldg} OCCUPIED latency exceeded 0.6 ms/step: {ms_per_step:.3f}"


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
    print("ALL TESTS PASSED!")
