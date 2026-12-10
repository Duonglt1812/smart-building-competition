"""Optuna sampler using CMA-ES with Margin on normalized mixed-type parameters."""

from __future__ import annotations

import numpy as np
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.samplers import BaseSampler
from optuna.trial import TrialState


_FIVE_MIN_STEP_PARAMS = {"coast_window_min", "holiday_grace_min"}


def _derive_trial_seed(sampler_seed: int, trial_number: int) -> int:
    return int(
        np.random.SeedSequence([sampler_seed, trial_number]).generate_state(
            1, dtype=np.uint32
        )[0]
    )


class WarmCmaSampler(BaseSampler):
    """Rebuild complete generations from SQLite after a restart."""

    def __init__(self, specs, center: dict, sigma: float, seed: int):
        from cmaes import CMAwM

        self._optimizer_type = CMAwM
        self._distributions = {}
        for spec in specs:
            if spec.kind == "int":
                step = 5 if spec.name in _FIVE_MIN_STEP_PARAMS else 1
                distribution = IntDistribution(int(spec.low), int(spec.high), step=step)
            else:
                distribution = FloatDistribution(spec.low, spec.high)
            if not distribution.single():
                self._distributions[spec.name] = distribution
        if len(self._distributions) < 2 or set(center) != set(self._distributions):
            raise ValueError("CMA-ES needs at least two dimensions and a full TPE center")
        self._lows = np.array([d.low for d in self._distributions.values()])
        highs = np.array([d.high for d in self._distributions.values()])
        self._widths = highs - self._lows
        self._integer = np.array([
            isinstance(d, IntDistribution) for d in self._distributions.values()
        ])
        self._int_steps = np.array(
            [
                d.step if isinstance(d, IntDistribution) else 0
                for d in self._distributions.values()
            ],
            dtype=float,
        )
        self._center = (np.array([center[n] for n in self._distributions]) - self._lows) / self._widths
        self._sigma = sigma
        self._seed = seed
        self.proposal: dict = {}

    def infer_relative_search_space(self, study, trial):
        return self._distributions.copy()

    def sample_relative(self, study, trial, search_space):
        if search_space != self._distributions:
            raise ValueError("CMA-ES requires the same joint search space for every trial")
        bounds = np.tile((0.0, 1.0), (len(self._distributions), 1))
        optimizer = self._optimizer_type(
            mean=self._center.copy(),
            sigma=self._sigma,
            bounds=bounds,
            steps=np.where(self._integer, self._int_steps / self._widths, 0.0),
            seed=self._seed,
        )
        generation = []
        for previous in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
            raw = np.asarray(previous.user_attrs["cma_vector"], dtype=float)
            generation.append((raw, previous.value))
            if len(generation) == optimizer.population_size:
                optimizer.tell(generation)
                generation = []

        # A failed attempt consumes a trial number, never a member of a generation.
        optimizer.reseed_rng(_derive_trial_seed(self._seed, trial.number))
        encoded, raw = optimizer.ask()
        values = self._lows + self._widths * encoded
        params = {}
        for name, dist, value, is_int, step_val in zip(
            self._distributions,
            self._distributions.values(),
            values,
            self._integer,
            self._int_steps,
        ):
            if is_int:
                step = int(step_val)
                snapped = int(dist.low) + int(round((value - dist.low) / step)) * step
                params[name] = max(int(dist.low), min(int(dist.high), snapped))
            else:
                params[name] = float(min(dist.high, max(dist.low, value)))
        self.proposal = {
            "cma_vector": raw.tolist(),
            "cma_generation": optimizer.generation,
            "cma_population_size": optimizer.population_size,
        }
        return params

    def sample_independent(self, study, trial, param_name, param_distribution):
        raise ValueError(f"CMA-ES did not jointly sample {param_name}")
