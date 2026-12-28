"""Synthetic heating faults. All quantities are illustrative."""
from dataclasses import asdict, dataclass
import json

import numpy as np


STEP_HOURS = 0.25
DAY = 96
FIT_END = 14 * DAY
TEST_START = 21 * DAY


def simulate(seed=42):
    """Generate five weeks of quarter-hour samples, with faults in weeks 4 and 5."""
    rng = np.random.default_rng(seed)
    t = np.arange(35 * DAY)
    hour = (t % DAY) / 4
    occupied = ((hour >= 7) & (hour < 18)).astype(float)
    outdoor = 8 + 5 * np.cos((hour - 14) * np.pi / 12) + rng.normal(0, 1, t.size)
    command = np.clip((14 - outdoor) / 14 + .15 * occupied, 0, 1)

    # Half-open intervals in sample indices relative to the start of the test block.
    events = [(d * DAY + 4 * h, d * DAY + 4 * h + n)
              for d, h, n in [(1, 10, 8), (3, 2, 6), (5, 14, 4),
                              (7, 8, 12), (9, 13, 5), (12, 4, 8)]]
    actual = command.copy()
    for a, b in events:
        actual[TEST_START + a:TEST_START + b] = 1.0
    coil = 17 + .1 * outdoor + 12 * actual + rng.normal(0, .6, t.size)

    # A damped, delayed response to surplus heat plus unrelated room disturbances.
    state = np.zeros_like(command)
    noise = rng.normal(0, .18, t.size)
    for i in range(1, len(t)):
        state[i] = .80 * state[i-1] + .15 * (actual[i-1] - command[i-1]) + noise[i]
    room = 20 + .8 * occupied + .04 * outdoor + state
    context = np.column_stack([np.ones(t.size), outdoor, occupied])
    equipment = np.column_stack([context, command])
    return {"room": (context, room), "coil": (equipment, coil)}, events


def detector(x, y, quantile=.99):
    """Fit on weeks 1–2, calibrate on week 3 and score later samples only."""
    if x.ndim != 2 or y.shape != (len(x),) or len(x) <= TEST_START:
        raise ValueError("Expected aligned features and observations spanning all splits")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing or non-finite input")
    beta = np.linalg.lstsq(x[:FIT_END], y[:FIT_END], rcond=None)[0]
    residual = y - x @ beta
    limit = float(np.quantile(residual[FIT_END:TEST_START], quantile))
    # Reset alarm state when testing begins. Require two consecutive high readings.
    high = residual[TEST_START:] > limit
    active = high & np.r_[False, high[:-1]]
    return beta, limit, active


@dataclass(frozen=True)
class Counts:
    events: int
    hits: int
    missed: int
    reference_hours: float
    reference_starts: int
    starts_per_100_reference_hours: float


def evaluate(active, events, step_hours=STEP_HOURS):
    """Count incident alarms first, then assign each onset to an event or reference."""
    active = np.asarray(active)
    if active.ndim != 1 or active.dtype.kind != "b" or not len(active):
        raise ValueError("Expected a nonempty boolean alarm sequence")
    if not np.isfinite(step_hours) or step_hours <= 0:
        raise ValueError("Sample duration must be finite and positive")
    onset = active & ~np.r_[False, active[:-1]]
    reference = np.ones(active.size, dtype=bool)
    hits = 0
    last_end = 0
    for start, end in events:
        if not (last_end <= start < end <= len(active)):
            raise ValueError("Events must be sorted, disjoint, nonempty and in range")
        hits += int(onset[start:end].any())
        reference[start:end] = False
        last_end = end
    hours = float(reference.sum() * step_hours)
    if hours == 0:
        raise ValueError("The reference period has zero duration")
    count = int(onset[reference].sum())
    return Counts(len(events), hits, len(events)-hits, hours, count, 100 * count / hours)


def run():
    channels, events = simulate()
    results = {}
    for name, (x, y) in channels.items():
        _, limit, active = detector(x, y)
        results[name] = {"threshold_c": limit, **asdict(evaluate(active, events))}
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
