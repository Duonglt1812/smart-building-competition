"""Benchmark one RLS instance with a deterministic synthetic thermal episode."""

import platform
from itertools import cycle, islice
from statistics import median
from time import perf_counter_ns

import numpy as np

from smart_buildings.baselines import g36_components
from smart_buildings.baselines.online_sysid import OnlineThermalRLS

_STEPS = 8_640
_REPEATS = 7


def _observations():
    rng = np.random.default_rng(2026)
    oat = rng.uniform(281.0, 305.0, _STEPS)
    effort = rng.uniform(0.1, 1.0, _STEPS)
    heating = rng.integers(0, 2, _STEPS).astype(bool)
    effort[2_000:3_440] = 0.0  # 72 consecutive hours without conditioning.

    samples = []
    mean = 294.0
    for outside, command, is_heating in zip(oat.tolist(), effort.tolist(), heating):
        heat, cool = (command, 0.0) if is_heating else (0.0, command)
        samples.append((mean - 0.2, mean + 0.2, mean, outside, heat, cool))
        mean += 0.004 * (outside - mean) + 0.35 * (heat - cool)
    return samples


def _print_timings(label, records):
    print(
        f"{label}: {median(records):.5f} ms/call (median), "
        f"{min(records):.5f}–{max(records):.5f} ms/call (range)"
    )


def main():
    print(f"{platform.platform()}, {platform.processor()}")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    print(f"{_REPEATS} timed runs of {_STEPS:,} calls each after one warm-up run")

    samples = _observations()
    update_times = []
    model = OnlineThermalRLS()
    for _ in range(_REPEATS + 1):
        model.reset()
        start = perf_counter_ns()
        for sample in samples:
            model.update(*sample)
        update_times.append((perf_counter_ns() - start) / (_STEPS * 1e6))
    _print_timings("update (one model/AHU)", update_times[1:])

    if not hasattr(g36_components, "ThermalLeadTime"):
        print("predict_lead_time: awaiting TV1's g36_components.ThermalLeadTime")
        return

    queries = [
        (286, 295, 284, 291, 296, 1.05),  # Heating.
        (292, 303, 308, 291, 296, 1.05),  # Cooling.
        (286, 303, 296, 291, 296, 1.05),  # Both.
        (292, 295, 294, 291, 296, 1.05),  # Already comfortable.
    ]
    assert all(model.predict_lead_time(*query).is_ready for query in queries)
    batch = list(islice(cycle(queries), _STEPS))
    rollout_times = []
    for _ in range(_REPEATS + 1):
        start = perf_counter_ns()
        for query in batch:
            model.predict_lead_time(*query)
        rollout_times.append((perf_counter_ns() - start) / (_STEPS * 1e6))
    _print_timings("predict_lead_time (one model/AHU)", rollout_times[1:])


if __name__ == "__main__":
    main()
