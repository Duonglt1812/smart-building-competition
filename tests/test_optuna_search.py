"""Tests for the TV2 search runner using deterministic evaluator callbacks."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    import optuna
except ModuleNotFoundError as exc:
    if exc.name != "optuna":
        raise
    raise unittest.SkipTest("Install optimization/requirements.txt to test TV2 search") from exc

from optimization.optuna_search import ScenarioResult, cvar_20, run_search
from smart_buildings.baselines.g36_components import PolicyConfig


class OptunaSearchTest(unittest.TestCase):
    def test_cvar_weights_boundary_scenario(self):
        self.assertAlmostEqual(cvar_20(list(range(1, 9))), (8 + 0.6 * 7) / 1.6)
        self.assertEqual(cvar_20([3.0]), 3.0)
        with self.assertRaises(ValueError):
            cvar_20([1.0, float("nan")])

    def test_resume_and_export_completed_trials(self):
        with tempfile.TemporaryDirectory(prefix="tv2 test ") as tmp:
            root = Path(tmp)
            calls = []

            def evaluate(config, scenarios, steps, seed, trial_dir):
                calls.append((config, seed, trial_dir))
                return {
                    "hot": ScenarioResult(-2.0 * steps, steps),
                    "cold": ScenarioResult(-4.0 * steps, steps),
                }

            def run(n_trials, steps=30):
                return run_search(
                    output_dir=root,
                    evaluate=evaluate,
                    evaluation_id="test-v1",
                    scenario_ids=("cold", "hot"),
                    steps=steps,
                    seed=7,
                    n_trials=n_trials,
                )

            run(2)
            resumed = run(1)
            self.assertEqual(len(resumed.trials), 3)
            self.assertEqual([trial.value for trial in resumed.trials], [4.0] * 3)
            self.assertEqual(calls[0][0], PolicyConfig())
            self.assertNotEqual(calls[1][0], calls[2][0])
            self.assertEqual([call[1] for call in calls], [7] * 3)
            self.assertEqual(len({call[2] for call in calls}), 3)
            exported = json.loads((root / "study.json").read_text(encoding="utf-8"))
            self.assertEqual(exported["trials"][2]["scenarios"]["hot"]["loss"], 2.0)
            self.assertEqual(exported["trials"][2]["cvar_20"], 4.0)
            self.assertEqual(exported["trials"][2]["state"], "COMPLETE")
            best_config = json.loads((root / "best_config.json").read_text(encoding="utf-8"))
            self.assertEqual(best_config, PolicyConfig().to_dict())
            with self.assertRaisesRegex(ValueError, "Study settings differ"):
                run(1, steps=31)

    def test_incomplete_horizon_is_logged_as_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def incomplete(_config, _scenarios, _steps, _seed, _trial_dir):
                return {"cold": ScenarioResult(-1.0, 2)}

            with self.assertRaisesRegex(ValueError, "cold: expected 3 steps"):
                run_search(
                    output_dir=root,
                    evaluate=incomplete,
                    evaluation_id="incomplete-test",
                    scenario_ids=("cold",),
                    steps=3,
                    n_trials=1,
                )
            exported = json.loads((root / "study.json").read_text(encoding="utf-8"))
            self.assertEqual(exported["trials"][0]["state"], "FAIL")
            self.assertIn("cold: expected 3 steps", exported["trials"][0]["error"])
            self.assertFalse((root / "best_config.json").exists())


if __name__ == "__main__":
    unittest.main()
