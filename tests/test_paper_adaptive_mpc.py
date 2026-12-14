"""Unit and integration tests for Paper MPC v4 (v4_adaptive_mpc)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np
import pytest

from smart_buildings.baselines.paper_adaptive_mpc import (
    PaperAdaptiveMPCPolicy,
    Settings,
    V1_ECONOMIC_SETTINGS,
    V4_ADAPTIVE_MPC_SETTINGS,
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


def test_v1_economic_settings_flags() -> None:
    cfg = V1_ECONOMIC_SETTINGS
    assert cfg == Settings()
    assert cfg.schedule_edges is True
    assert cfg.dense_supply is True
    assert cfg.coupled is True
    assert cfg.adaptive_margin is True
    assert cfg.economic_dispatch is True
    assert cfg.exact_physics is False
    assert cfg.sequence_mpc is False
    assert cfg.room_setback == 0.0


def test_v4_settings_flags_and_invariants() -> None:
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


def test_transfer_policy_uses_v1_economic_by_default_and_handles_nan_sensors() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)

        policy = TransferPolicy(meta, spec)
        assert policy.use_paper_mpc is True
        assert isinstance(policy._paper_mpc, PaperAdaptiveMPCPolicy)
        assert policy._paper_mpc.cfg == V1_ECONOMIC_SETTINGS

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

        # Corrupt sensor observations with NaN / +Inf / -Inf
        bad_obs = np.array(obs, dtype=np.float64, copy=True)
        bad_obs[policy._paper_mpc.t_idx[0]] = np.nan
        bad_obs[policy._paper_mpc.o_idx[0]] = np.inf
        bad_obs[policy._paper_mpc.index["hws_supply_water_temperature_sensor"]] = -np.inf
        bad_obs[policy._paper_mpc.f_idx[0]] = np.nan
        bad_obs[policy._paper_mpc.index["num_occupants"]] = np.nan

        bad_act = policy.get_action(bad_obs)
        assert np.isfinite(bad_act["continuous_action"]).all()
        assert np.all((bad_act["continuous_action"] >= -1.0) & (bad_act["continuous_action"] <= 1.0))
        assert np.isin(bad_act["discrete_action"], [0, 1]).all()
        assert np.isfinite(policy._paper_mpc.theta).all()
        assert np.isfinite(policy._paper_mpc.P).all()
    finally:
        env.close()


def test_transfer_policy_legacy_fallback_toggle() -> None:
    folder = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    env = load_hybrid_environment(folder / "config.gin")
    try:
        spec = env.action_spec()
        meta = create_building_meta_data(env, folder)
        legacy = TransferPolicy(meta, spec, use_paper_mpc=False)
        assert legacy.use_paper_mpc is False
        assert legacy._paper_mpc is None
    finally:
        env.close()


def test_build_submission_bundles_paper_adaptive_mpc() -> None:
    bs = _load_build_submission()
    assert "paper_adaptive_mpc" in bs.MODULES
    nb = bs.build_notebook()
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "PaperAdaptiveMPCPolicy" in joined
    assert "TransferPolicy" in joined
