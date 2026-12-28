import unittest

import numpy as np

from heating import TEST_START, detector, evaluate, run, simulate


class EventCounting(unittest.TestCase):
    def test_repeated_onsets_in_one_event_only_hit_once(self):
        result = evaluate([False, True, False, True, False], [(1, 4)])
        self.assertEqual((result.hits, result.reference_starts), (1, 0))

    def test_continuous_alarm_is_not_recounted_at_either_boundary(self):
        result = evaluate([True, True, True, True], [(1, 3)])
        self.assertEqual((result.hits, result.missed), (0, 1))
        self.assertEqual(result.reference_starts, 1)
        self.assertEqual(result.reference_hours, .5)
        self.assertEqual(result.starts_per_100_reference_hours, 200)

    def test_half_open_event_bounds(self):
        result = evaluate([False, True, False, True, True], [(1, 3)], step_hours=.5)
        self.assertEqual(result.hits, 1)
        self.assertEqual(result.reference_starts, 1)
        self.assertEqual(result.reference_hours, 1.5)
        self.assertAlmostEqual(result.starts_per_100_reference_hours, 100 / 1.5)

    def test_one_alarm_cannot_hit_two_adjacent_events(self):
        result = evaluate([False, True, True, True, False], [(1, 2), (2, 4)])
        self.assertEqual((result.events, result.hits, result.missed), (2, 1, 1))

    def test_fault_free_reference(self):
        result = evaluate([False, True, True, False, True], [])
        self.assertEqual(result.events, 0)
        self.assertEqual(result.reference_starts, 2)
        self.assertEqual(result.reference_hours, 1.25)

    def test_invalid_ranges_or_duration(self):
        for events in [[(0, 2), (1, 3)], [(-1, 1)], [(3, 4)], [(2, 2)], [(0, 3)]]:
            with self.subTest(events=events), self.assertRaises(ValueError):
                evaluate([False]*3, events)
        with self.assertRaises(ValueError):
            evaluate([True], [], step_hours=0)


class Chronology(unittest.TestCase):
    def test_changing_test_targets_cannot_change_the_fit_or_threshold(self):
        channels, _ = simulate()
        for x, y in channels.values():
            beta, threshold, _ = detector(x, y)
            changed = y.copy()
            changed[TEST_START:] += 500
            new_beta, new_threshold, _ = detector(x, changed)
            np.testing.assert_array_equal(new_beta, beta)
            self.assertEqual(new_threshold, threshold)

    def test_alarm_needs_two_consecutive_readings_without_lookahead(self):
        x = np.ones((TEST_START + 6, 1))
        y = np.zeros(len(x))
        y[TEST_START:] = [1, 0, 1, 1, 1, 0]
        _, _, alarm = detector(x, y)
        np.testing.assert_array_equal(alarm, [False, False, False, True, True, False])

    def test_reference_duration_does_not_depend_on_the_detector(self):
        summary = run()
        for result in summary.values():
            self.assertEqual(result["events"], 6)
            self.assertEqual(result["reference_hours"], 325.25)
            self.assertEqual(result["hits"] + result["missed"], 6)


if __name__ == "__main__":
    unittest.main()
