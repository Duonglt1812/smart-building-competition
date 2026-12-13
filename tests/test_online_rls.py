"""Synthetic thermal episodes and the shared TV1 prediction contract."""

from math import log1p

import numpy as np
import pytest

from smart_buildings.baselines import g36_components
from smart_buildings.baselines.online_sysid import (
    OnlineThermalRLS,
    PerAHUThermalBank,
    _project_theta_metric,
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


_CALIBRATED = dict(forget_lambda=0.9985, theta_prior=(0.0, 0.05, 0.08, -0.08),
                   idle_leak=0.0005, bias_bound=0.08)


def _update_bank_sample(bank, sample):
    bank.update_all(*(np.full(bank.n_ahu, value) for value in sample[:6]), dt_min=sample[6])


def _train_bank(bank, steps=520, **options):
    for sample in _synthetic_episode(steps, **options):
        _update_bank_sample(bank, sample)


@pytest.mark.parametrize("n_ahu", [0, -1, 1.5, True])
def test_bank_rejects_invalid_size(n_ahu):
    with pytest.raises(ValueError, match="n_ahu"):
        PerAHUThermalBank(n_ahu)


@pytest.mark.parametrize("kwargs", [
    {"theta_prior": (0, 1)}, {"theta_prior": (0, np.nan, .1, -.1)},
    {"theta_prior": (0, -.1, .1, -.1)}, {"theta_prior": (0, 20, .1, -.1)},
    {"theta_prior": (0, .05, -.1, -.1)}, {"theta_prior": (.2, .05, .1, -.1)},
    {"idle_leak": -1}, {"idle_leak": np.nan}, {"bias_bound": -1},
    {"sharing_strength": np.inf}, {"sharing_strength": 1.1},
    {"max_gap_min": 0}, {"max_gap_min": np.nan}, {"forget_lambda": 0},
])
def test_bank_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        PerAHUThermalBank(2, **kwargs)


@pytest.mark.parametrize("k", [1, 3, 9])
def test_bank_without_sharing_matches_scalar_oracle(k):
    bank = PerAHUThermalBank(k, share_prior=False, max_gap_min=10.0)
    scalars = [OnlineThermalRLS(**_CALIBRATED) for _ in range(k)]
    episodes = [iter(_synthetic_episode(420, seed=10+i, intervals=(3., 5., 7.))) for i in range(k)]
    for _ in range(420):
        rows = np.array([next(episode) for episode in episodes])
        # Use a common elapsed interval; independent means, OAT and efforts.
        # Oracle equivalence does not assume the generated trajectory is exact.
        dt = rows[0, 6]
        bank.update_all(*rows[:, :6].T, dt_min=dt)
        for model, row in zip(scalars, rows):
            model.update(*row[:6], dt_min=dt)
    for i, scalar in enumerate(scalars):
        np.testing.assert_allclose(bank.theta_scaled[i], scalar._theta, atol=1e-12)
        np.testing.assert_allclose(bank.diagnostics()["covariance"][i], scalar._cov, atol=1e-12)
        assert bank._models[i]._previous == scalar._previous
        assert bank._models[i]._active_count == scalar._active_count
        actual = bank.predict_ahu_leads(rows[:, 0], rows[:, 1], rows[:, 3], 291, 296, 1.05)[i]
        expected = scalar.predict_lead_time(*rows[i, :2], rows[i, 3], 291, 296, 1.05)
        assert (actual.lead_time_min, actual.direction, actual.is_ready) == (expected.lead_time_min, expected.direction, expected.is_ready)
        assert actual.est_tau_min == pytest.approx(expected.est_tau_min, rel=1e-12)


def test_bank_means_extrema_and_actions_are_ahu_local(monkeypatch):
    bank = PerAHUThermalBank(2, share_prior=False)
    recorded = [[], []]
    for i, model in enumerate(bank._models):
        monkeypatch.setattr(model, "_fit_transition", lambda x, y, i=i: recorded[i].append((x.copy(), y)))
    bank.update_all([289, 299], [291, 301], [290, 300], [310, 280], [1, 0], [0, 1])
    bank.update_all([289, 299], [291, 301], [290.25, 299.8], [270, 320], [0, 0], [0, 0])
    bank.update_all([289, 299], [291, 301], [290.25, 299.8], [270, 320], [0, 0], [0, 0])
    np.testing.assert_allclose(recorded[0][0][0], [1, 1, 1, 0])
    np.testing.assert_allclose(recorded[1][0][0], [1, -1, 0, 1])
    assert recorded[0][0][1] == pytest.approx(.25)
    assert recorded[1][0][1] == pytest.approx(-.2)
    assert recorded[0][1][0][2] == 0
    assert recorded[1][1][0][3] == 0


@pytest.mark.parametrize("field", range(6))
def test_bank_shape_failure_is_atomic(field):
    bank = PerAHUThermalBank(3)
    args = [np.full(3, v) for v in (293, 295, 294, 285, .8, 0)]
    args[field] = np.zeros(2)
    with pytest.raises(ValueError, match="shape"):
        bank.update_all(*args)
    assert not bank.diagnostics()["valid_observations"].any()
    assert all(model._elapsed_min is None for model in bank._models)


@pytest.mark.parametrize("field,bad", [(0, np.nan), (1, np.inf), (2, 300),
                                        (3, 20), (4, 1.1), (5, -.1)])
def test_bank_invalid_ahu_does_not_corrupt_or_bridge_healthy_peer(field, bad):
    bank = PerAHUThermalBank(2, share_prior=False)
    args = [np.full(2, float(v)) for v in (293, 295, 294, 285, .8, 0)]
    bank.update_all(*args)
    broken = [v.copy() for v in args]
    broken[field][0] = bad
    bank.update_all(*broken)
    assert bank.diagnostics()["latest_valid"].tolist() == [False, True]
    bank.update_all(*args)
    assert bank.diagnostics()["fitted_transitions"].tolist() == [0, 2]
    np.testing.assert_array_equal(bank.theta_scaled[0], _CALIBRATED["theta_prior"])
    assert bank.predict_ahu_leads([293, 293], [295, 295], 285, 291, 296, 1)[0].is_ready is False


@pytest.mark.parametrize("dt", [0, -1, np.nan, np.inf, 10])
def test_bank_unknown_or_long_gap_breaks_transition(dt):
    bank = PerAHUThermalBank(1)
    args = [[293], [295], [294], 285, [.8], [0]]
    bank.update_all(*args)
    bank.update_all(*args, dt_min=dt)
    assert bank.diagnostics()["fitted_transitions"].tolist() == [0]
    bank.update_all(*args)
    assert bank.diagnostics()["fitted_transitions"].tolist() == [int(dt == 10)]


def test_bank_empty_group_and_sensor_outage_age_but_do_not_fit():
    bank = PerAHUThermalBank(2)
    _train_bank(bank)
    for _ in range(864):  # 72 hours of invalid samples for AHU 0.
        bank.update_all([np.nan, 293], [np.nan, 295], [np.nan, 294], 294, [0, 0], [0, 0])
    state = bank.diagnostics()
    assert state["active_age_min"][0].tolist() == [4320, 4320]
    assert state["prior_source"][0].tolist() == ["invalid", "invalid"]
    assert not state["ready_by_direction"][0].any()
    leads = bank.predict_ahu_leads([np.nan, 293], [np.nan, 295], 294, 291, 296, 1)
    assert len(leads) == 2 and not leads[0].is_ready


def test_bank_heterogeneous_models_learn_and_predict_independently():
    bank = PerAHUThermalBank(2, share_prior=False, bias_bound=None)
    truths = [np.array([-.01, .006, .48, -.38]), np.array([.01, .012, .26, -.52])]
    episodes = [iter(_synthetic_episode(1800, theta=truth, seed=i)) for i, truth in enumerate(truths)]
    for _ in range(1800):
        rows = np.array([next(e) for e in episodes])
        bank.update_all(*rows[:, :6].T)
    np.testing.assert_allclose(bank.theta_physical, truths, atol=.004, rtol=.02)
    results = bank.predict_ahu_leads([288, 292], [294, 299], [291, 300], [291, 291], [296, 296], [1, 1.2])
    assert [r.direction for r in results] == ["heat", "cool"]
    assert all(r.is_ready for r in results)
    assert results[0].lead_time_min != results[1].lead_time_min


def test_bank_shares_only_weak_gains_without_borrowing_certainty():
    bank = PerAHUThermalBank(2, sharing_strength=.2)
    independent = PerAHUThermalBank(2, share_prior=False)
    for row in _synthetic_episode(520, theta=np.array([0, .004, .48, -.38])):
        # Donor gets excitation, recipient remains idle at its own temperature.
        args = [[row[0], 293], [row[1], 295], [row[2], 294], [row[3], 294],
                [row[4], 0], [row[5], 0]]
        bank.update_all(*args)
        independent.update_all(*args)
    state = bank.diagnostics()
    reference = independent.diagnostics()
    assert state["prior_source"][1].tolist() == ["shared", "shared"]
    assert state["donor_count"][1].tolist() == [1, 1]
    assert state["excited_transitions"][1].tolist() == [0, 0]
    assert not state["ready_by_direction"][1].any()
    np.testing.assert_array_equal(state["covariance"], reference["covariance"])
    np.testing.assert_array_equal(state["excited_transitions"], reference["excited_transitions"])
    np.testing.assert_allclose(bank.theta_scaled[:, :2], independent.theta_scaled[:, :2])
    assert bank.theta_scaled[1, 2] > independent.theta_scaled[1, 2]
    # A ready donor is untouched by sharing, and covariance arrays do not alias.
    np.testing.assert_array_equal(bank.theta_scaled[0], independent.theta_scaled[0])
    assert not np.shares_memory(bank._models[0]._cov, bank._models[1]._cov)


def test_bank_donor_selection_is_order_independent_and_direction_specific():
    banks = [PerAHUThermalBank(3, sharing_strength=.2) for _ in range(2)]
    permutation = np.array([2, 0, 1])
    for row in _synthetic_episode(520, heat_only=True):
        args = np.array([[row[0], 293, 293], [row[1], 295, 295], [row[2], 294, 294],
                         [row[3], 294, 294], [row[4], 0, 0], [row[5], 0, 0]])
        banks[0].update_all(*args)
        banks[1].update_all(*args[:, permutation])
    np.testing.assert_allclose(banks[0].theta_scaled[permutation], banks[1].theta_scaled, atol=1e-13)
    assert banks[0].diagnostics()["donor_count"][1].tolist() == [1, 0]


def test_bank_no_donor_or_single_ahu_preserves_existing_anchor():
    one = PerAHUThermalBank(1)
    many = PerAHUThermalBank(3)
    scalar = OnlineThermalRLS(**_CALIBRATED)
    for row in _synthetic_episode(310, off=range(310)):
        _update_bank_sample(one, row)
        _update_bank_sample(many, row)
        scalar.update(*row)
    np.testing.assert_array_equal(one.theta_scaled[0], scalar._theta)
    np.testing.assert_allclose(many.theta_scaled, np.tile(scalar._theta, (3, 1)), atol=1e-12, rtol=1e-12)
    assert not many.diagnostics()["donor_count"].any()


def test_bank_multiple_donors_have_no_iteration_order_feedback():
    banks = [PerAHUThermalBank(4, sharing_strength=.2) for _ in range(2)]
    permutation = np.array([3, 2, 1, 0])
    episodes = [iter(_synthetic_episode(520, theta=np.array([0., .004, gain, -gain]), seed=i))
                for i, gain in enumerate((.12, .2, .3))]
    for _ in range(520):
        rows = np.array([next(episode)[:6] for episode in episodes] + [(293, 295, 294, 294, 0, 0)])
        banks[0].update_all(*rows.T)
        banks[1].update_all(*rows[permutation].T)
    np.testing.assert_allclose(banks[0].theta_scaled[permutation], banks[1].theta_scaled, atol=1e-13)
    assert banks[0].diagnostics()["donor_count"][3].tolist() == [3, 3]


def test_bank_snapshots_reset_and_prediction_are_side_effect_free():
    bank = PerAHUThermalBank(3)
    _train_bank(bank)
    before = bank.diagnostics()
    for _ in range(3):
        leads = bank.predict_ahu_leads([288, 292, 291], [294, 299, 296], 294, 291, 296, 1)
        assert [r.direction for r in leads] == ["heat", "cool", "none"]
        assert all(r.is_ready for r in leads)
    for key, value in before.items():
        np.testing.assert_array_equal(value, bank.diagnostics()[key])
        value[:] = 0
    bank.theta_scaled[:] = 0
    assert bank.theta_physical[0, 2] > 0
    bank.reset()
    after = bank.diagnostics()
    np.testing.assert_array_equal(after["theta_scaled"], np.tile(_CALIBRATED["theta_prior"], (3, 1)))
    assert not after["valid_observations"].any()
    assert not after["fitted_transitions"].any()
    assert not after["ready_by_direction"].any()
    assert not after["donor_count"].any()


def test_bank_prediction_validates_shape_and_each_ahu_separately():
    bank = PerAHUThermalBank(2)
    _train_bank(bank)
    for target in ([291], [[291, 291]]):
        with pytest.raises(ValueError, match="shape"):
            bank.predict_ahu_leads([288, 288], [294, 294], 291, target, 296, 1)
    leads = bank.predict_ahu_leads([288, 288], [294, 294], 291, [300, 291], 296, 1)
    assert not leads[0].is_ready and leads[1].is_ready
    leads = bank.predict_ahu_leads([288, 288], [294, 294], 291, 291, 296, [np.nan, 1])
    assert not leads[0].is_ready and leads[1].is_ready


def test_metric_projection_satisfies_kkt_for_correlated_covariance():
    rng = np.random.default_rng(12)
    lo = (-.08, 0., 1e-4, -np.inf)
    hi = (.08, np.inf, np.inf, -1e-4)
    for _ in range(60):
        matrix = rng.normal(size=(4, 4))
        cov = matrix @ matrix.T + np.eye(4) * .1
        unc = rng.normal(size=4)
        projected = _project_theta_metric(unc, cov, lo, hi)
        gradient = np.linalg.solve(cov, projected - unc)
        for j in range(4):
            assert lo[j] - 1e-12 <= projected[j] <= hi[j] + 1e-12
            if np.isclose(projected[j], lo[j], atol=1e-12, rtol=0):
                assert gradient[j] >= -1e-9
            elif np.isclose(projected[j], hi[j], atol=1e-12, rtol=0):
                assert gradient[j] <= 1e-9
            else:
                assert abs(gradient[j]) < 1e-9


@pytest.mark.parametrize("forget", [1.0, .9985, 1e-300])
def test_bank_batched_covariance_and_active_constraints_match_scalar(forget):
    bank = PerAHUThermalBank(3, forget_lambda=forget, share_prior=False)
    scalars = [OnlineThermalRLS(**{**_CALIBRATED, "forget_lambda": forget}) for _ in range(3)]
    rng = np.random.default_rng(614)
    hit = np.zeros(4, dtype=bool)
    for _ in range(100):
        oat = rng.choice((180., 350.), 3)
        heat, cool = rng.random((2, 3))
        changed = 294 - .006 * (oat - 294) - .55 * heat + .5 * cool
        for mean, h, c, dt in [(np.full(3, 294.), heat, cool, 5.),
                                (changed, heat * 0, cool * 0, 5.),
                                (np.full(3, 294.), heat * 0, cool * 0, 0.)]:
            bank.update_all(np.full(3, 280), np.full(3, 310), mean, oat, h, c, dt_min=dt)
            for i, model in enumerate(scalars):
                model.update(280, 310, mean[i], oat[i], h[i], c[i], dt)
        for i, model in enumerate(scalars):
            np.testing.assert_allclose(bank.theta_scaled[i], model._theta, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(bank._models[i]._cov, model._cov, atol=1e-9, rtol=1e-9)
        spectrum = np.linalg.eigvalsh(bank.diagnostics()["covariance"])
        assert spectrum.min() >= 1e-4 - 1e-12
        assert spectrum.max() <= 4 + 1e-12
        theta = bank.theta_scaled
        hit |= [np.any(abs(theta[:, 0]) == .08), np.any(theta[:, 1] == 0),
                np.any(theta[:, 2] == 1e-4), np.any(theta[:, 3] == -1e-4)]
    assert hit.all()


def test_bank_8640_steps_with_sparse_ahu_outage_idle_and_reactivation():
    from benchmarks.benchmark_per_ahu_rls import synthetic_samples

    bank = PerAHUThermalBank(3)
    for step, sample in enumerate(synthetic_samples(3, 8640)):
        sample[:, 2] = [293, 295, 294, 294, 0, 0]  # Permanently weak AHU.
        if 1000 <= step < 1100:
            sample[:3, 0] = np.nan  # Healthy peer must continue learning.
        bank.update_all(*sample)
        leads = bank.predict_ahu_leads(sample[0], sample[1], sample[3], 291, 296, 1.05)
        assert all(np.isfinite(lead.lead_time_min) for lead in leads)
        if step in (999, 1000, 1099, 1100, 3264, 8639):
            state = bank.diagnostics()
            assert np.isfinite(state["theta_scaled"]).all()
            spectrum = np.linalg.eigvalsh(state["covariance"])
            assert spectrum.min() >= 1e-4 - 1e-12 and spectrum.max() <= 4 + 1e-12
            assert not state["ready_by_direction"][2].any()
            if step in (1000, 1099):
                assert not leads[0].is_ready
    assert bank.diagnostics()["ready_by_direction"][:2].all()
    assert bank.diagnostics()["prior_source"][2].tolist() == ["shared", "shared"]


def test_bank_invalid_and_stale_donors_cannot_share():
    bank = PerAHUThermalBank(2)
    for row in _synthetic_episode(520):
        bank.update_all([row[0], 293], [row[1], 295], [row[2], 294],
                        [row[3], 294], [row[4], 0], [row[5], 0])
    assert bank.diagnostics()["donor_count"][1].tolist() == [1, 1]
    bank.update_all([np.nan, 293], [295, 295], [294, 294], 294, [0, 0], [0, 0])
    assert not bank.diagnostics()["donor_count"].any()
    bank.update_all([293, 293], [295, 295], [294, 294], 294, [0, 0], [0, 0], dt_min=4320)
    assert not bank.diagnostics()["donor_count"].any()
    assert not bank.diagnostics()["ready_by_direction"].any()
