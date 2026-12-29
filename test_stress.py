import unittest

import numpy as np

from heating import DAY, TEST_START, detector
from stress import OFFSET_C, aggregate, recenter, scenarios, score


class SensorChecks(unittest.TestCase):
    def test_remove_only_the_command(self):
        _, s = scenarios(12)
        x, y = s['coil_with_command']
        reduced, target = s['coil_context_only']
        np.testing.assert_array_equal(reduced, x[:, :-1])
        np.testing.assert_array_equal(y, target)

    def test_offset_changes_only_test_measurements(self):
        _, s = scenarios(33)
        x, y = s['coil_with_command']
        x2, y2 = s['coil_offset']
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(y[:TEST_START], y2[:TEST_START])
        np.testing.assert_allclose(y2[TEST_START:] - y[TEST_START:], OFFSET_C)
        self.assertEqual(detector(x, y)[1], detector(x2, y2)[1])

    def test_recenter_does_not_look_ahead(self):
        _, s = scenarios(5)
        cut = TEST_START + DAY
        x, y = s['coil_offset']
        altered = y.copy()
        altered[cut+1:] += 20
        np.testing.assert_array_equal(recenter(x, altered)[:cut+1], recenter(x, y)[:cut+1])
        np.testing.assert_allclose(s['normal_recentered'][1][cut:], s['offset_recentered'][1][cut:])

    def test_pooled_rate_and_pairing(self):
        a, b = list(score(2)), list(score(5))
        for value in aggregate(a + b).values():
            self.assertEqual(value['events'], 12)
            self.assertEqual(value['hours'], 602.5)
            self.assertAlmostEqual(value['rate'], value['starts'] * 100 / 602.5)
        with self.assertRaises(ValueError):
            aggregate(a + b[1:])
        with self.assertRaises(ValueError):
            aggregate(a + a)
