"""Guards for the personal extension; no tests of team controller internals."""
from pathlib import Path
from types import SimpleNamespace
import subprocess

import numpy as np
import pytest

from smart_buildings.baselines.solo_policy import BASELINE_SHA, SoloPolicy, make_policy
from smart_buildings.baselines.transfer_policy import TransferPolicy

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = (0.16, 0.45, 0.112, 0.25)


def small_policy(*, ready=True, exchange=0.001):
    policy = object.__new__(SoloPolicy)
    policy.solo_coast_enabled = True
    policy.n_ahu = 1
    policy.solo_coast_checks = policy.solo_forecast_ready = policy.solo_threshold_changes = 0
    policy._thermal_bank = SimpleNamespace(
        _prediction_ready=np.full((1, 2), ready), _latest_valid=np.array([True]),
        theta_physical=np.array([[0.0, exchange, 0.08, -0.08]]),
    )
    return policy


def thresholds(policy, temperatures=(295.0, 296.0), oat=280.0):
    t = np.array(temperatures)
    return policy._coasting_thresholds(0, t, np.full(t.size, 294.),
                                       np.full(t.size, 297.), oat, 0.20, DEFAULTS)


def test_ready_passive_forecast_and_conservative_wake():
    policy = small_policy()
    ce, he, cw, hw = thresholds(policy)
    # 10-minute forecast of the worst zone: 16*(1-.999**2) K.
    drift = 16.0 * (1.0 - 0.999**2)
    assert he == pytest.approx(0.20 + drift + 0.03)
    assert hw == pytest.approx(0.14 + drift + 0.03)
    assert he < DEFAULTS[1] and hw < DEFAULTS[3]
    assert ce >= DEFAULTS[0] and cw >= DEFAULTS[2]
    assert policy.solo_forecast_ready == 1
    # A leaky AHU needs a much earlier wake, even if this prevents new coasting.
    assert thresholds(small_policy(exchange=0.05))[3] > 1.0


@pytest.mark.parametrize("fault", ["not_ready", "stale", "nan_theta", "nan_sensor", "nan_oat", "wrong_shape"])
def test_unreliable_forecast_falls_back(fault):
    policy = small_policy()
    t, oat = (295., 296.), 280.
    if fault == "not_ready":
        policy._thermal_bank._prediction_ready[:] = False
    elif fault == "stale":
        policy._thermal_bank._latest_valid[:] = False
    elif fault == "nan_theta":
        policy._thermal_bank.theta_physical[0, 0] = np.nan
    elif fault == "nan_sensor":
        t = (np.nan, 296.)
    elif fault == "nan_oat":
        oat = np.nan
    elif fault == "wrong_shape":
        policy._thermal_bank.theta_physical = np.ones((2, 4))
    assert thresholds(policy, t, oat) == DEFAULTS


def test_off_forecast_does_not_mutate_estimator():
    policy = small_policy()
    before = policy._thermal_bank.theta_physical.copy()
    thresholds(policy)
    np.testing.assert_array_equal(before, policy._thermal_bank.theta_physical)


@pytest.fixture(scope="module")
def real_building():
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    cfg = ROOT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1"
    env = load_hybrid_environment(cfg / "config.gin")
    env.metrics_path = None
    meta = create_building_meta_data(env, cfg)
    obs, _ = env.reset()
    return env, meta, env.action_spec(), obs


def test_disabled_flag_and_reset_reproduce_baseline(real_building):
    env, meta, spec, initial = real_building
    base = TransferPolicy(meta, spec)
    disabled = SoloPolicy(meta, spec, candidate="a", enabled=False)
    obs = initial.copy()
    # Replay the identical trajectory to both policies, including occupied load.
    for step in range(48):
        replay = obs.copy()
        replay[base.idx_comfort_now] = replay[base.idx_comfort_soon] = 1.0
        replay[base.idx_num_occupants] = 10.0
        a, b = base.get_action(replay), disabled.get_action(replay)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        obs, _, _, _, _ = env.step(a)
    disabled.reset()
    fresh = TransferPolicy(meta, spec)
    expected = fresh.get_action(initial)
    for key, val in disabled.get_action(initial).items():
        np.testing.assert_array_equal(val, expected[key])


def test_hook_keeps_frozen_v32_actions_exactly(real_building):
    _, meta, spec, obs = real_building
    source = subprocess.check_output(
        ["git", "show", f"{BASELINE_SHA}:smart_buildings/baselines/transfer_policy.py"],
        cwd=ROOT, text=True, encoding="utf-8",
    )
    namespace = {"__name__": "frozen_v32"}
    exec(compile(source, "frozen_v32.py", "exec"), namespace)
    frozen, current = namespace["TransferPolicy"](meta, spec), make_policy(meta, spec, "s0")
    for step in range(80):
        replay = obs.copy()
        replay[current.idx_comfort_now] = replay[current.idx_comfort_soon] = float(step >= 10)
        replay[current.idx_num_occupants] = 10.0 if step >= 10 else 0.0
        replay[current._z_temp_idx] = (294.5 + .8 * np.sin(step / 5) - current.zone_temp_mean) / current.zone_temp_std
        a, b = frozen.get_action(replay), current.get_action(replay)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("candidate", ["a", "b", "h", "w"])
def test_candidate_action_reset_and_estimator_receives_final_action(real_building, candidate):
    from solo_eval import check_action
    _, meta, spec, obs = real_building
    policy = make_policy(meta, spec, candidate)
    capture = []
    original_update = policy._thermal_bank.update_all

    def record(*args, **kwargs):
        capture.append((args[4].copy(), args[5].copy()))
        return original_update(*args, **kwargs)

    policy._thermal_bank.update_all = record
    replay = obs.copy()
    replay[policy.idx_comfort_now] = replay[policy.idx_comfort_soon] = 1.0
    replay[policy.idx_num_occupants] = 10.0
    for step in range(8):
        action = policy.get_action(replay)
        check_action(action, spec)
        expected = policy._compute_ahu_final_efforts(action["continuous_action"], action["discrete_action"])
        np.testing.assert_array_equal(capture[-1][0], expected[0])
        np.testing.assert_array_equal(capture[-1][1], expected[1])
    policy.reset()
    fresh = make_policy(meta, spec, candidate)
    action, expected = policy.get_action(replay), fresh.get_action(replay)
    for key in action:
        np.testing.assert_array_equal(action[key], expected[key])
    assert policy.solo_forecast_ready == 0


def test_b_changes_only_requested_config(real_building):
    _, meta, spec, _ = real_building
    base, b = make_policy(meta, spec, "s0"), make_policy(meta, spec, "b")
    changed = {k: v for k, v in b._economic_planner.cfg.to_dict().items()
               if v != base._economic_planner.cfg.to_dict()[k]}
    assert changed == {"oa_heat_pa_min": 260., "min_cool_margin_k": .12, "mid_cool_margin_k": .18}
    assert b.cfg == base.cfg


def test_hws_economic_reset_preserves_heavy_load_guard(real_building):
    _, meta, spec, _ = real_building
    base, h = make_policy(meta, spec, "s0"), make_policy(meta, spec, "h")
    for max_error in (0.5, 2.0):
        actions = []
        for policy in (base, h):
            continuous = policy._cont_template.copy()
            discrete = np.zeros(policy.n_discrete, dtype=np.int32)
            continuous[policy._all_reheat_idx_arr] = 1.0
            action = policy._emit_hws_command(continuous, discrete, 0.1, 280., max_heat_global=max_error)
            actions.append(action)
        if max_error > 1.5:
            assert actions[0]["continuous_action"][h.water_temp_idx] == 1.0
            assert actions[1]["continuous_action"][h.water_temp_idx] == 1.0
        else:
            assert actions[1]["continuous_action"][h.water_temp_idx] < actions[0]["continuous_action"][h.water_temp_idx]
            assert actions[1]["continuous_action"][h.water_pressure_idx] >= actions[0]["continuous_action"][h.water_pressure_idx]


def test_warm_hws_compensates_with_lower_pressure(real_building):
    _, meta, spec, _ = real_building
    base, warm = make_policy(meta, spec, "s0"), make_policy(meta, spec, "w")
    actions = []
    for policy in (base, warm):
        continuous = policy._cont_template.copy()
        continuous[policy._all_reheat_idx_arr] = 1.0
        actions.append(policy._emit_hws_command(continuous, np.zeros(policy.n_discrete, dtype=np.int32),
                                               0.1, 280., max_heat_global=0.5))
    assert actions[1]["continuous_action"][warm.water_temp_idx] > actions[0]["continuous_action"][warm.water_temp_idx]
    assert actions[1]["continuous_action"][warm.water_pressure_idx] <= actions[0]["continuous_action"][warm.water_pressure_idx]
