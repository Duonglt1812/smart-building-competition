"""Synthetic thermal episodes and the shared TV1 prediction contract."""

from math import log1p

import numpy as np
import pytest

from smart_buildings.baselines import g36_components
from smart_buildings.baselines.online_sysid import (
    OnlineThermalRLS,
    _rollout_minutes,
    _thermal_time_constant,
)

_PRIOR = np.array([0.0, 0.004, 0.35, -0.35])
_FEATURE_SCALE = np.array([1.0, 20.0, 1.0, 1.0])


def _synthetic_episode(
    steps, *, theta=_PRIOR, seed=2026, intervals=(5.0,), off=None, heat_only=False
):
    rng = np.random.default_rng(seed)
    mean_k = 294.0
    last_dt = 5.0
    for step in range(steps):
        oat_k = 293.0 + rng.uniform(-12.0, 12.0)
        effort = rng.uniform(0.10, 1.0)
        heating = heat_only or bool(rng.integers(2))
        heat, cool = (effort, 0.0) if heating else (0.0, effort)
        if off is not None and step in off:
            heat = cool = 0.0
        dt = float(rng.choice(intervals))

        yield (mean_k - 0.2, mean_k + 0.2, mean_k, oat_k, heat, cool, last_dt)

        delta_per_step = theta @ [1.0, oat_k - mean_k, heat, cool]
        mean_k += float(delta_per_step) * dt / 5.0
        last_dt = dt


def _train(model, steps, **episode_options):
    for sample in _synthetic_episode(steps, **episode_options):
        model.update(*sample)


@pytest.fixture
def lead_time_type():
    try:
        from smart_buildings.baselines.g36_components import ThermalLeadTime
    except ImportError:
        pytest.skip("TV1's g36_components.ThermalLeadTime is pending on this checkout")
    return ThermalLeadTime


@pytest.fixture
def trained():
    model = OnlineThermalRLS()
    _train(model, 460)
    assert model._direction_ready(0) and model._direction_ready(1)
    return model


def test_initialization_and_reset():
    model = OnlineThermalRLS()
    assert model._forget_lambda == 0.995
    initial_theta = model._theta.copy()
    initial_cov = model._cov.copy()
    np.testing.assert_array_equal(initial_theta / _FEATURE_SCALE, _PRIOR)
    np.testing.assert_array_equal(initial_cov, np.eye(4))
    assert model._previous is None
    assert model._elapsed_min is None
    assert not model._direction_ready(0)
    assert not model._direction_ready(1)

    _train(model, 400)
    assert model._direction_ready(0) and model._direction_ready(1)
    assert not np.array_equal(model._cov, initial_cov)
    model.reset()
    np.testing.assert_array_equal(model._theta, initial_theta)
    np.testing.assert_array_equal(model._cov, initial_cov)
    assert model._previous is None
    assert model._elapsed_min is None
    assert model._active_count == [0, 0]
    assert model._active_age_min == [4320.0, 4320.0]


@pytest.mark.parametrize("forget_lambda", [0.0, -0.5, 1.01, float("nan"), float("inf")])
def test_rejects_invalid_forgetting_factor(forget_lambda):
    with pytest.raises(ValueError, match="forget_lambda"):
        OnlineThermalRLS(forget_lambda)


def test_update_fits_previous_oat_and_action_with_current_elapsed_time():
    model = OnlineThermalRLS(forget_lambda=1.0)
    prior = model._theta.copy()
    # The building mean can lie above the zone extrema of an individual AHU.
    model.update(283.0, 286.0, 290.0, 310.0, 0.5, 0.0, dt_min=8.0)
    np.testing.assert_array_equal(model._theta, prior)
    np.testing.assert_array_equal(model._cov, np.eye(4))
    assert model._active_count == [0, 0]

    model.update(284.0, 287.0, 291.0, 270.0, 0.0, 0.8, dt_min=10.0)
    x = np.array([1.0, 1.0, 0.5, 0.0])
    gain = x / (1.0 + x @ x)
    target = 1.0 * 5.0 / 10.0
    np.testing.assert_allclose(model._theta, prior + gain * (target - x @ prior))
    np.testing.assert_allclose(model._cov, np.eye(4) - np.outer(gain, x))
    assert model._active_count == [1, 0]
    assert model._elapsed_min == 10.0


def test_learns_all_four_physical_coefficients():
    model = OnlineThermalRLS()
    truth = np.array([-0.015, 0.008, 0.48, -0.38])
    _train(model, 1_600, theta=truth, intervals=(3.0, 5.0, 7.0))
    estimate = model._theta / _FEATURE_SCALE
    assert abs(estimate[0] - truth[0]) < 0.004
    assert abs(estimate[1] - truth[1]) < 0.0002
    np.testing.assert_allclose(estimate[2:], truth[2:], atol=0.006, rtol=0.0)


def test_warmup_uses_elapsed_minutes(lead_time_type):
    model = OnlineThermalRLS()
    samples = iter(_synthetic_episode(289))
    for _ in range(288):
        model.update(*next(samples))
    assert model._elapsed_min == 1435.0
    assert model._direction_ready(0)
    assert model.predict_lead_time(288, 294, 291, 291, 296, 1.0) == lead_time_type(
        0.0, "none", False, None
    )

    model.update(*next(samples))
    assert model._elapsed_min == 1440.0
    assert model.predict_lead_time(288, 294, 291, 291, 296, 1.0).is_ready


def test_readiness_rejects_high_variance_even_with_enough_recent_transitions():
    model = OnlineThermalRLS()
    for step in range(300):
        model.update(293, 295, 294, 294, 0.1 if step >= 287 else 0.0, 0.0)
    assert model._active_count == [12, 0]
    assert model._active_age_min[0] == 0.0
    assert model._cov[2, 2] > 0.5
    assert not model._direction_ready(0)
    assert not model._direction_ready(1)


def test_fallback_is_specific_to_needed_direction(lead_time_type):
    model = OnlineThermalRLS()
    _train(model, 520, heat_only=True)
    assert model._direction_ready(0)
    assert not model._direction_ready(1)
    assert model.predict_lead_time(288, 294, 291, 291, 296, 1.0).is_ready
    assert model.predict_lead_time(292, 299, 298, 291, 296, 1.0) == lead_time_type(
        0.0, "none", False, None
    )
    assert model.predict_lead_time(288, 299, 294, 291, 296, 1.0) == lead_time_type(
        0.0, "none", False, None
    )


@pytest.mark.parametrize(
    ("case", "direction", "minutes"),
    [
        ((288, 294, 291), "heat", 45.0),
        ((292, 299, 300), "cool", 45.0),
        ((291, 296, 294), "none", 0.0),
        ((285, 298, 294), "heat", 85.0),
        ((290.88, 296.20, 293.5), "cool", 15.0),
    ],
    ids=["heat", "cool", "in-band", "dual-longer", "dual-tiebreak"],
)
def test_predicts_from_zone_extrema(trained, lead_time_type, case, direction, minutes):
    result = trained.predict_lead_time(*case, 291, 296, 1.0)
    assert isinstance(result, lead_time_type)
    assert (result.lead_time_min, result.direction, result.is_ready) == (
        minutes,
        direction,
        True,
    )
    assert result.est_tau_min == pytest.approx(-5.0 / log1p(-_PRIOR[1]))


def test_rollout_five_minute_steps_and_thermal_time_constant():
    assert _rollout_minutes(288, 291, 291, 0.004, 0.35, 1) == 45.0
    assert _rollout_minutes(299, 300, 296, 0.004, -0.35, -1) == 45.0
    assert _rollout_minutes(280, 180, 291, 0.004, 0.35, 1) == float("inf")
    assert _thermal_time_constant(0.004) == pytest.approx(-5.0 / log1p(-0.004))
    assert _thermal_time_constant(0.0) is None
    assert _thermal_time_constant(1.0) is None
    assert _thermal_time_constant(1.2) is None


@pytest.mark.parametrize(
    ("case", "safety_factor", "expected"),
    [
        ((290.95, 294, 291), 1.0, 15.0),
        ((288, 294, 291), 1.2, 54.0),
        ((288, 294, 291), 10.0, 270.0),
        ((280, 294, 180), 0.9, 270.0),
        ((292, 320, 350), 0.9, 270.0),
    ],
    ids=["floor", "ramp", "ceiling", "heat-unreachable", "cool-unreachable"],
)
def test_ramp_and_lead_time_limits(
    trained, lead_time_type, case, safety_factor, expected
):
    result = trained.predict_lead_time(*case, 291, 296, safety_factor)
    assert result.is_ready
    assert result.lead_time_min == pytest.approx(expected)


@pytest.mark.parametrize(
    ("index", "bad_value"),
    [
        (0, float("nan")),
        (0, 300.0),  # Inverted extrema.
        (1, 400.0),
        (2, float("inf")),
        (2, 22.0),  # Celsius passed as Kelvin.
        (3, -20.0),
        (4, -0.1),
        (5, 1.1),
        (5, float("nan")),
        (6, 0.0),
        (6, -5.0),
        (6, float("nan")),
        (6, float("inf")),
    ],
)
def test_invalid_input_breaks_transition_without_changing_estimate(index, bad_value):
    model = OnlineThermalRLS()
    valid = (293.0, 295.0, 294.0, 285.0, 0.8, 0.0, 5.0)
    model.update(*valid)
    bad = list(valid)
    bad[index] = bad_value
    model.update(*bad)
    assert model._previous is None
    model.update(*valid)  # Seed a new pair.
    np.testing.assert_array_equal(model._theta / _FEATURE_SCALE, _PRIOR)
    np.testing.assert_array_equal(model._cov, np.eye(4))
    assert model._active_count == [0, 0]
    model.update(*valid)
    assert model._active_count == [1, 0]


def test_jump_over_one_kelvin_per_minute_drops_both_sides_of_bad_sample():
    model = OnlineThermalRLS()
    normal = (293, 295, 294, 285, 0.8, 0.0, 2.0)
    model.update(*normal)
    model.update(296, 298, 297, 285, 0.8, 0.0, 2.0)
    assert model._previous is None
    model.update(*normal)
    np.testing.assert_array_equal(model._cov, np.eye(4))

    model.update(295, 297, 296, 285, 0.8, 0.0, 2.0)
    assert model._active_count == [1, 0]  # Exactly 1 K/min is allowed.


def test_invalid_prediction_inputs_and_latest_sensor_error(trained, lead_time_type):
    fallback = lead_time_type(0.0, "none", False, None)
    for inputs in [
        (float("nan"), 294, 291, 291, 296, 1.0),
        (288, 294, float("inf"), 291, 296, 1.0),
        (288, 294, 291, 296, 291, 1.0),
        (288, 294, 291, 291, 296, -1.0),
        (288, 294, 291, 291, 296, float("nan")),
    ]:
        assert trained.predict_lead_time(*inputs) == fallback
    trained.update(293, 295, float("nan"), 291, 0.5, 0.0)
    assert trained.predict_lead_time(288, 294, 291, 291, 296, 1.0) == fallback


def test_physical_projection_and_covariance_spectral_bounds():
    model = OnlineThermalRLS(forget_lambda=1.0)
    rng = np.random.default_rng(314)
    lowest_eigenvalue = 1.0
    physical_limits = [0.0, 1e-4, -1e-4]
    hit_limits = np.zeros(3, dtype=bool)
    for _ in range(1_600):
        mean = 294.0
        oat = float(rng.choice((180.0, 350.0)))
        heat, cool = rng.random(2)
        # These deliberately reversed effects would make ordinary RLS unphysical.
        updated_mean = mean - 0.006 * (oat - mean) - 0.55 * heat + 0.50 * cool
        model.update(293, 295, mean, oat, heat, cool)
        model.update(292, 296, updated_mean, oat, 0.0, 0.0)
        model.update(293, 295, mean, oat, 0.0, 0.0, dt_min=0.0)
        np.testing.assert_array_equal(model._cov, model._cov.T)
        spectrum = np.linalg.eigvalsh(model._cov)
        lowest_eigenvalue = min(lowest_eigenvalue, spectrum[0])
        assert spectrum[0] >= 1e-4 - 1e-12
        assert spectrum[-1] <= 4.0 + 1e-12
        assert model._theta[1] >= 0.0
        assert model._theta[2] >= 1e-4
        assert model._theta[3] <= -1e-4
        hit_limits |= model._theta[1:] == physical_limits

    assert lowest_eigenvalue == pytest.approx(1e-4, abs=1e-12)
    assert hit_limits.all()

    idle = OnlineThermalRLS()
    for _ in range(350):
        idle.update(293, 295, 294, 294, 0.0, 0.0)
    assert np.linalg.eigvalsh(idle._cov)[-1] == pytest.approx(4.0)


@pytest.mark.parametrize(("weak_heat", "leak"), [(0.04, 0.005), (0.05, 0.0)])
def test_prior_anchor_uses_previous_command_and_strict_threshold(weak_heat, leak):
    model = OnlineThermalRLS()
    model.update(293, 295, 294, 294, 0.8, 0.4)
    model.update(293, 297, 295, 295, weak_heat, 0.04)
    before = model._theta.copy()
    prior = _PRIOR * _FEATURE_SCALE
    assert np.linalg.norm(before - prior) > 0.1

    # Use exactly the model's prediction to isolate anchoring from innovation.
    delta = before @ [1.0, 0.0, weak_heat, 0.04]
    model.update(293, 297, 295 + delta, 295, 0.8, 0.4)
    np.testing.assert_allclose(
        model._theta, before + leak * (prior - before), atol=1e-13
    )


def test_8640_steps_with_72_hours_off_and_reactivation():
    model = OnlineThermalRLS()
    off = range(2000, 3440)
    for step, sample in enumerate(_synthetic_episode(8640, off=off)):
        model.update(*sample)
        assert np.isfinite(model._theta).all()
        assert np.isfinite(model._cov).all()
        if step in (off.start, off.stop, off.stop + 500, 8639):
            spectrum = np.linalg.eigvalsh(model._cov)
            assert spectrum[0] >= 1e-4 - 1e-12 and spectrum[-1] <= 4.0 + 1e-12
            expected_ready = step != off.stop
            assert model._direction_ready(0) == expected_ready
            assert model._direction_ready(1) == expected_ready
            if step == off.stop:
                assert model._active_age_min == [4320.0, 4320.0]


def test_instances_do_not_share_state():
    first = OnlineThermalRLS()
    second = OnlineThermalRLS()
    _train(first, 460)
    second.update(293, 295, 294, 294, 0.0, 0.5)
    assert first._active_count[0] >= 12
    assert second._active_count == [0, 0]
    assert not np.shares_memory(first._theta, second._theta)
    assert not np.shares_memory(first._cov, second._cov)
    first.reset()
    assert second._previous == (294.0, 294.0, 0.0, 0.5)


def test_returns_exact_tv1_type(trained, lead_time_type):
    estimate = trained.predict_lead_time(288, 294, 291, 291, 296, 1.0)
    assert type(estimate) is lead_time_type is g36_components.ThermalLeadTime
    assert estimate.direction in {"heat", "cool", "none"}
