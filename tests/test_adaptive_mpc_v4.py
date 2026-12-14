"""Unit and integration tests for AdaptiveMPCV4Policy and submission packaging."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

from smart_buildings.baselines.adaptive_mpc_v4 import (
    AdaptiveMPCV4Policy,
    Settings,
    V4_ADAPTIVE_MPC_SETTINGS,
    VARIANTS,
)
from smart_buildings.baselines.g36_components import PolicyConfig
from smart_buildings.baselines.transfer_policy import TransferPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_build_submission():
    spec = importlib.util.spec_from_file_location(
        "build_submission", PROJECT_ROOT / "optimization" / "build_submission.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load optimization/build_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_valid_action(action: dict[str, np.ndarray], spec: dict) -> None:
    cont = action["continuous_action"]
    disc = action["discrete_action"]
    assert cont.dtype == np.float32
    assert disc.dtype == np.int32
    assert cont.shape == spec["continuous_action"].shape
    assert disc.shape == spec["discrete_action"].shape
    assert np.isfinite(cont).all()
    assert np.all((cont >= -1.0) & (cont <= 1.0))
    assert np.isin(disc, [0, 1]).all()


def test_v4_adaptive_mpc_settings_flags_and_invariants() -> None:
    cfg = V4_ADAPTIVE_MPC_SETTINGS
    assert cfg.exact_physics is True
    assert cfg.sequence_mpc is True
    assert cfg.allocate_terminals is True
    assert cfg.recovery_qp is True
    assert cfg.storage_vent is True
    assert cfg.room_setback == 4.0
    assert cfg.deep_setback is True
    assert cfg.conservative_exits is True
    assert cfg.cooling_observer is True
    assert cfg.robust_guards is True

    with pytest.raises(ValueError, match="Cooling observer"):
        Settings(cooling_observer=True)

    with pytest.raises(ValueError, match="Inverse control"):
        Settings(inverse_start=True)


def test_transfer_policy_uses_v4_by_default_and_handles_nan_sensors() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)

        policy = TransferPolicy(meta, spec)
        assert policy.use_adaptive_mpc is True
        assert isinstance(policy._adaptive_mpc, AdaptiveMPCV4Policy)
        assert policy._adaptive_mpc.cfg == V4_ADAPTIVE_MPC_SETTINGS

        obs, _ = env.reset()
        for _ in range(12):
            act = policy.get_action(obs)
            _assert_valid_action(act, spec)
            obs, reward, done, trunc, _ = env.step(act)
            assert np.isfinite(reward)
            if done or trunc:
                break

        bad_obs = np.array(obs, dtype=np.float64, copy=True)
        bad_obs[policy._adaptive_mpc.t_idx[0]] = np.nan
        bad_obs[policy._adaptive_mpc.o_idx[0]] = np.inf
        bad_obs[policy._adaptive_mpc.index["hws_supply_water_temperature_sensor"]] = -np.inf
        bad_obs[policy._adaptive_mpc.f_idx[0]] = np.nan
        bad_obs[policy._adaptive_mpc.index["num_occupants"]] = np.nan

        bad_act = policy.get_action(bad_obs)
        _assert_valid_action(bad_act, spec)
        assert np.isfinite(policy._adaptive_mpc.theta).all()
        assert np.isfinite(policy._adaptive_mpc.P).all()
    finally:
        env.close()


def test_transfer_policy_reset_restores_bit_exact_v4_rollout() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)
        policy = TransferPolicy(meta, spec)

        first_rollout = []
        obs, _ = env.reset()
        for _ in range(10):
            act = policy.get_action(obs)
            _assert_valid_action(act, spec)
            first_rollout.append((act["continuous_action"].copy(), act["discrete_action"].copy()))
            obs, _, done, trunc, _ = env.step(act)
            if done or trunc:
                break

        policy.reset()
        assert policy._adaptive_mpc.t == 0
        obs, _ = env.reset()
        for step_idx, (exp_cont, exp_disc) in enumerate(first_rollout):
            act = policy.get_action(obs)
            assert np.array_equal(act["continuous_action"], exp_cont), f"Continuous drift at step {step_idx}"
            assert np.array_equal(act["discrete_action"], exp_disc), f"Discrete drift at step {step_idx}"
            obs, _, done, trunc, _ = env.step(act)
            if done or trunc:
                break
    finally:
        env.close()


def test_transfer_policy_legacy_fallback_toggle_and_config_override() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)

        legacy_flag = TransferPolicy(meta, spec, use_adaptive_mpc=False)
        assert legacy_flag.use_adaptive_mpc is False
        assert legacy_flag._adaptive_mpc is None

        legacy_cfg = TransferPolicy(meta, spec, config=PolicyConfig())
        assert legacy_cfg.use_adaptive_mpc is False
        assert legacy_cfg._adaptive_mpc is None

        legacy_rls = TransferPolicy(meta, spec, use_rls=False)
        assert legacy_rls.use_adaptive_mpc is False
        assert legacy_rls._adaptive_mpc is None
    finally:
        env.close()


def test_transfer_policy_v4_skips_legacy_stack_init() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)

        v4_policy = TransferPolicy(meta, spec)
        assert v4_policy.name == "transfer"
        assert not hasattr(v4_policy, "ahu_controllers")
        assert v4_policy._thermal_estimator is None
        assert v4_policy._thermal_bank is None
        assert v4_policy._economic_planner is None
        v4_policy.reset()

        legacy_policy = TransferPolicy(meta, spec, use_adaptive_mpc=False)
        assert hasattr(legacy_policy, "ahu_controllers")
        assert len(legacy_policy.ahu_controllers) >= 1
    finally:
        env.close()


def test_custom_adaptive_mpc_variant_v3_executes_cleanly() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)
        policy = TransferPolicy(meta, spec, adaptive_mpc_settings=VARIANTS["v3_air_mpc"])
        assert policy.use_adaptive_mpc is True
        assert policy._adaptive_mpc.cfg == VARIANTS["v3_air_mpc"]

        obs, _ = env.reset()
        for _ in range(6):
            act = policy.get_action(obs)
            _assert_valid_action(act, spec)
            obs, reward, done, trunc, _ = env.step(act)
            assert np.isfinite(reward)
            if done or trunc:
                break
    finally:
        env.close()


def test_build_submission_bundles_adaptive_mpc_v4() -> None:
    bs = _load_build_submission()
    assert bs.MODULES == (
        "g36_components",
        "online_sysid",
        "economic_mpc",
        "adaptive_mpc_v4",
        "transfer_policy",
    )
    nb = json.loads(json.dumps(bs.build_notebook()))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert [c["id"] for c in cells] == [
        "setup",
        "g36_components",
        "online_sysid",
        "economic_mpc",
        "adaptive_mpc_v4",
        "transfer_policy",
        "serve",
    ]
    serve_source = "".join(cells[-1]["source"])
    assert "if spec is None or spec.loader is None" in serve_source
    assert "import smart_buildings.baselines" in "".join(cells[0]["source"])
    assert "AdaptiveMPCV4Policy" in "".join("".join(c["source"]) for c in cells)
    assert "TransferPolicy" in serve_source

