"""Exercise the per-AHU thermal model with reproducible synthetic episodes."""

from __future__ import annotations

import math
import unittest
from random import Random
from time import perf_counter

import numpy as np

from smart_buildings.baselines.g36_components import ThermalLeadTime
from smart_buildings.baselines.online_sysid import OnlineThermalRLS

_BIAS = 0.01
_OAT_GAIN = 0.006
_HEAT_GAIN = 0.48
_COOL_GAIN = -0.42
_HEAT_AND_COOL = ((0, 0), (0.35, 0), (0.75, 0), (1, 0), (0, 0.35), (0, 0.75), (0, 1))


def _step(model, temp, oat, heat, cool, dt=5.0):
    model.update(temp - 0.4, temp + 0.4, temp, oat, heat, cool, dt)
    change = _BIAS + _OAT_GAIN * (oat - temp) + _HEAT_GAIN * heat + _COOL_GAIN * cool
    return temp + change * dt / 5.0


def _fit(model, steps=289, dt=5.0, efforts=_HEAT_AND_COOL):
    rng = Random(21)
    temp = 294.0
    for _ in range(steps):
        oat = rng.uniform(278.0, 312.0)
        heat, cool = rng.choice(efforts)
        temp = _step(model, temp, oat, heat, cool, dt)


def _heat_forecast(model):
    return model.predict_lead_time(291.0, 296.0, 285.0, 294.0, 297.0, 1.0)


def _cool_forecast(model):
    return model.predict_lead_time(295.0, 300.0, 305.0, 294.0, 297.0, 1.0)


class OnlineThermalRLSTest(unittest.TestCase):
    def test_forgetting_factor_accepts_one_and_rejects_invalid_values(self):
        model = OnlineThermalRLS(forget_lambda=1.0)
        _fit(model)
        self.assertTrue(_heat_forecast(model).is_ready)
        for invalid in (-0.5, 0.0, 1.01, math.nan, math.inf):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                OnlineThermalRLS(forget_lambda=invalid)

    def test_first_day_fallback_and_episode_reset(self):
        model = OnlineThermalRLS()
        independent_ahu = OnlineThermalRLS()
        fallback = ThermalLeadTime(0.0, "none", False, None)
        self.assertEqual(_heat_forecast(model), fallback)
        _fit(model, steps=288)
        self.assertEqual(_heat_forecast(model), fallback)

        model.reset()
        _fit(model)
        self.assertTrue(_heat_forecast(model).is_ready)
        self.assertEqual(_heat_forecast(independent_ahu), fallback)
        model.reset()
        self.assertEqual(_heat_forecast(model), fallback)
        self.assertFalse(model.predict_lead_time(295, 296, 295, 294, 297, 1).is_ready)

    def test_only_excited_and_identifiable_directions_are_ready(self):
        for efforts in (((0, 0),), ((1, 0),), ((0, 0), (1, 1))):
            with self.subTest(efforts=efforts):
                model = OnlineThermalRLS()
                _fit(model, efforts=efforts)
                self.assertFalse(_heat_forecast(model).is_ready)
                self.assertFalse(_cool_forecast(model).is_ready)
        model = OnlineThermalRLS()
        _fit(model, efforts=((0, 0), (0.4, 0), (1, 0)))
        self.assertTrue(_heat_forecast(model).is_ready)
        self.assertFalse(_cool_forecast(model).is_ready)
        self.assertFalse(model.predict_lead_time(291, 300, 290, 294, 297, 1).is_ready)

    def test_heat_and_cool_rollout_with_nondefault_step(self):
        model = OnlineThermalRLS()
        _fit(model, steps=241, dt=7.5)
        for result, direction, temp, target, oat, offset in (
            (_heat_forecast(model), "heat", 291.0, 294.0, 285.0, _BIAS + _HEAT_GAIN),
            (_cool_forecast(model), "cool", 300.0, 297.0, 305.0, _BIAS + _COOL_GAIN),
        ):
            with self.subTest(direction=direction):
                self.assertTrue(result.is_ready)
                self.assertEqual(result.direction, direction)
                self.assertIsNotNone(result.est_tau_min)
                self.assertAlmostEqual(result.est_tau_min, -5.0 / math.log1p(-_OAT_GAIN), delta=100)
                # Continuous crossing time for the same discrete model, used
                # as a reference for the rollout's within-step interpolation.
                equilibrium = oat + offset / _OAT_GAIN
                ratio = (target - equilibrium) / (temp - equilibrium)
                expected = 5.0 * math.log(ratio) / math.log1p(-_OAT_GAIN)
                self.assertAlmostEqual(result.lead_time_min, expected, delta=3.0)

    def test_lead_time_bounds_safety_factor_and_mixed_load(self):
        model = OnlineThermalRLS()
        _fit(model)
        heat = _heat_forecast(model)
        scaled = model.predict_lead_time(291, 296, 285, 294, 297, 1.4)
        self.assertAlmostEqual(scaled.lead_time_min, heat.lead_time_min * 1.4)
        self.assertEqual(model.predict_lead_time(293.99, 296, 285, 294, 297, 1).lead_time_min, 15)
        self.assertEqual(model.predict_lead_time(291, 296, 285, 294, 297, 100).lead_time_min, 270)
        unreachable = model.predict_lead_time(280, 296, 180, 294, 297, 0.9)
        self.assertEqual(
            (unreachable.lead_time_min, unreachable.direction, unreachable.is_ready),
            (270, "heat", True),
        )
        inside = model.predict_lead_time(295, 296, 305, 294, 297, 1)
        self.assertEqual((inside.lead_time_min, inside.direction, inside.is_ready), (0, "none", True))
        mixed = model.predict_lead_time(293.9, 303, 305, 294, 297, 1)
        self.assertEqual(mixed.direction, "cool")

    def test_invalid_telemetry_breaks_the_transition_pair(self):
        model = OnlineThermalRLS()
        _fit(model)
        for args in (
            (291, 296, math.inf, 294, 297, 1),
            (math.nan, 296, 285, 294, 297, 1),
            (296, 291, 285, 294, 297, 1),
            (291, 296, 285, 298, 297, 1),
            (291, 296, 285, 294, 297, 0),
        ):
            with self.subTest(args=args):
                self.assertFalse(model.predict_lead_time(*args).is_ready)

        for args in (
            (294, 296, math.nan, 280, 0, 0, 5),
            (294, 296, 295, math.inf, 0, 0, 5),
            (294, 296, 295, 280, -1, 0, 5),
            (294, 296, 295, 280, 0, 0, 0),
            (310, 312, 311, 280, 0, 0, 5),
        ):
            with self.subTest(args=args):
                theta, cov = model._theta.copy(), model._cov.copy()
                model.update(*args)
                self.assertFalse(_heat_forecast(model).is_ready)
                model.update(294, 296, 295, 285, 0, 0)
                np.testing.assert_array_equal(model._theta, theta)
                np.testing.assert_array_equal(model._cov, cov)
                self.assertTrue(_heat_forecast(model).is_ready)

    def test_long_episode_with_72_hours_off(self):
        model = OnlineThermalRLS()
        rng = Random(21)
        temp = 294.0
        active_elapsed = 0.0
        for step in range(8640):
            oat = rng.uniform(278.0, 312.0)
            heat, cool = rng.choice(_HEAT_AND_COOL)
            if 3000 <= step < 3864:
                heat, cool = 0.0, 0.0
            start = perf_counter()
            temp = _step(model, temp, oat, heat, cool)
            active_elapsed += perf_counter() - start

            self.assertTrue(np.isfinite(model._theta).all())
            self.assertTrue(np.isfinite(model._cov).all())
            lower, *_, upper = np.linalg.eigvalsh(model._cov)
            self.assertGreaterEqual(lower, 1e-4 - 1e-9)
            self.assertLessEqual(upper, 4.0 + 1e-9)
            self.assertGreaterEqual(model._theta[1], 0.0)
            self.assertGreaterEqual(model._theta[2], 1e-4)
            self.assertLessEqual(model._theta[3], -1e-4)
            if step in (2999, 3900, 8639):
                self.assertTrue(_heat_forecast(model).is_ready)
                self.assertTrue(_cool_forecast(model).is_ready)
            if step == 2999:
                heat_gain_before_off = model._theta[2]
            if step == 3864:
                self.assertFalse(_heat_forecast(model).is_ready)
                self.assertFalse(_cool_forecast(model).is_ready)
                self.assertLess(abs(model._theta[2] - 0.35), abs(heat_gain_before_off - 0.35))
            if step % 3 == 0:
                for result in (_heat_forecast(model), _cool_forecast(model)):
                    self.assertTrue(math.isfinite(result.lead_time_min))
                    if result.est_tau_min is not None:
                        self.assertTrue(math.isfinite(result.est_tau_min))
        print(f"RLS update with synthetic input: {active_elapsed * 1000 / 8640:.3f} ms/step/AHU")


if __name__ == "__main__":
    unittest.main()
