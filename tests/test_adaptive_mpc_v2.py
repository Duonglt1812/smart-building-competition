"""Unit and integration tests for Adaptive MPC v2 (v2_economic)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np

from smart_buildings.baselines.adaptive_mpc_v2 import (
    AdaptiveMPCV2Policy,
    V2_ECONOMIC_SETTINGS,
)
from smart_buildings.baselines.transfer_policy import TransferPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_build_submission():
    spec = importlib.util.spec_from_file_location(
        "build_submission", PROJECT_ROOT / "optimization" / "build_submission.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v2_economic_settings_flags() -> None:
    cfg = V2_ECONOMIC_SETTINGS
    assert cfg.adaptive_hws is True
    assert cfg.hws_mode == 1
    assert cfg.exact_physics is True
    assert cfg.multi_economic is True
    assert cfg.pressure_capping is True
    assert cfg.w_comf == 2.0
    assert cfg.margin_scale == 1.0
    assert cfg.precool_guard is True
    assert cfg.eod_coast is True
    assert cfg.robust_guards is True


def test_transfer_policy_uses_v2_by_default_and_handles_nan_sensors() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)

        policy = TransferPolicy(meta, spec)
        assert policy.use_adaptive_mpc is True
        assert isinstance(policy._adaptive_mpc, AdaptiveMPCV2Policy)
        assert policy._adaptive_mpc.cfg == V2_ECONOMIC_SETTINGS

        obs, _ = env.reset()
        for _ in range(12):
            act = policy.get_action(obs)
            cont, disc = act["continuous_action"], act["discrete_action"]
            assert cont.dtype == np.float32
            assert disc.dtype == np.int32
            assert cont.shape == spec["continuous_action"].shape
            assert disc.shape == spec["discrete_action"].shape
            assert np.isfinite(cont).all()
            assert np.all((cont >= -1.0) & (cont <= 1.0))
            assert np.isin(disc, [0, 1]).all()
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
        assert np.isfinite(bad_act["continuous_action"]).all()
        assert np.all((bad_act["continuous_action"] >= -1.0) & (bad_act["continuous_action"] <= 1.0))
        assert np.isin(bad_act["discrete_action"], [0, 1]).all()
        assert np.isfinite(policy._adaptive_mpc.theta).all()
        assert np.isfinite(policy._adaptive_mpc.P).all()
    finally:
        env.close()


def test_transfer_policy_legacy_fallback_toggle() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)
        legacy = TransferPolicy(meta, spec, use_adaptive_mpc=False)
        assert legacy.use_adaptive_mpc is False
        assert legacy._adaptive_mpc is None
    finally:
        env.close()


def test_build_submission_bundles_adaptive_mpc_v2() -> None:
    bs = _load_build_submission()
    assert "adaptive_mpc_v2" in bs.MODULES
    nb = bs.build_notebook()
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "AdaptiveMPCV2Policy" in joined
    assert "TransferPolicy" in joined
