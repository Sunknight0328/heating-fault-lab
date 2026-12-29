"""Paired synthetic sensor comparison and a test-only calibration shift."""
import csv
from pathlib import Path

import numpy as np

from heating import DAY, FIT_END, TEST_START, detector, evaluate, simulate

OFFSET_C = 0.6
N_SEEDS = 100


def recenter(x, y):
    """Measure sensor bias during a known-normal commissioning day."""
    beta = np.linalg.lstsq(x[:FIT_END], y[:FIT_END], rcond=None)[0]
    normal = slice(TEST_START, TEST_START + DAY)
    bias = float(np.mean(y[normal] - x[normal] @ beta))
    corrected = y.copy()
    corrected[TEST_START + DAY:] -= bias
    return corrected


def scenarios(seed):
    channels, windows = simulate(seed)
    room_x, room_y = channels['room']
    coil_x, coil_y = channels['coil']
    shifted = coil_y.copy()
    shifted[TEST_START:] += OFFSET_C
    late = coil_y.copy()
    late[TEST_START + 7 * DAY:] += OFFSET_C
    # Keep the targets and weather fixed when removing the command column.
    return windows, {
        'room': (room_x, room_y),
        'coil_context_only': (room_x, coil_y),
        'coil_with_command': (coil_x, coil_y),
        'coil_offset': (coil_x, shifted),
        'normal_recentered': (coil_x, recenter(coil_x, coil_y)),
        'offset_recentered': (coil_x, recenter(coil_x, shifted)),
        'late_offset': (coil_x, late),
        'late_recentered': (coil_x, recenter(coil_x, late)),
    }


def score(seed):
    windows, models = scenarios(seed)
    if any(start < DAY for start, _ in windows):
        raise ValueError('Need one fault-free commissioning day')
    windows = [(a - DAY, b - DAY) for a, b in windows]
    for name, (x, y) in models.items():
        # Drop the commissioning samples before scoring and reset persistence.
        keep = np.r_[0:TEST_START, TEST_START+DAY:len(y)]
        _, _, active = detector(x[keep], y[keep], quantile=.99)
        result = evaluate(active, windows)
        yield dict(seed=seed, scenario=name, events=result.events, hits=result.hits,
                   starts=result.reference_starts, hours=result.reference_hours)


def aggregate(rows):
    grouped = {}
    for row in rows:
        group = grouped.setdefault(row['scenario'], {})
        if row['seed'] in group:
            raise ValueError('Duplicate scenario and seed')
        group[row['seed']] = row
    if not grouped or len({frozenset(group) for group in grouped.values()}) != 1:
        raise ValueError('Need matching seeds')
    result = {}
    for name, group in grouped.items():
        total = {k: sum(row[k] for row in group.values())
                 for k in ('hits', 'events', 'starts', 'hours')}
        total['rate'] = 100 * total['starts'] / total['hours']
        total['perfect_runs'] = sum(row['hits'] == row['events'] for row in group.values())
        result[name] = total
    return result


if __name__ == '__main__':
    data = [row for seed in range(N_SEEDS) for row in score(seed)]
    with Path(__file__).with_name('stress.csv').open('w', newline='', encoding='utf8') as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    for scenario, summary in aggregate(data).items():
        print(scenario, summary)
