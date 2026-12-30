import unittest

import numpy as np

from echoframe import (Echo, Grid, decide, demodulate, experiment,
                       peaks, range_doppler, reflect, render, transmit)


class RadioTests(unittest.TestCase):
    def setUp(self):
        self.g = Grid(n=64, m=32, cp=16)
        self.bits = np.random.default_rng(5).integers(0, 2, 4096)
        self.s, self.tx = transmit(self.bits, self.g)

    def test_noiseless_link(self):
        np.testing.assert_array_equal(self.bits, decide(demodulate(self.tx, self.g)))
        np.testing.assert_allclose(self.tx[:, :16], self.tx[:, -16:])
        self.assertAlmostEqual(np.mean(np.abs(self.tx[:, 16:]) ** 2), 1)

    def test_stationary_echo_gain_and_last_bin(self):
        rx = reflect(self.tx, [Echo(15, 0, 0.37)], self.g)
        rd = range_doppler(rx, self.s, self.g)
        self.assertEqual(peaks(rd, 1, self.g), [[15, 0]])
        self.assertAlmostEqual(rd.max(), 0.37, places=10)

    def test_opposite_velocities(self):
        for shift in (-6, 0, 4):
            with self.subTest(shift=shift):
                rx = reflect(self.tx, [Echo(0, shift * self.g.dv)], self.g)
                rd = range_doppler(rx, self.s, self.g)
                self.assertEqual(peaks(rd, 1, self.g), [[0, shift]])

    def test_known_scene(self):
        targets = [Echo(8, 16), Echo(22, -24, .55)]
        row = experiment("Тест", targets, [18])["frames"][0]
        self.assertEqual(row["peaks"], [[8, 4], [22, -6]])
        self.assertEqual(row["errors"], 0)
        self.assertEqual(row["message"], "Тест")

    def test_bit_errors_decrease_with_shared_noise(self):
        a = experiment("test", [], [-12, 0, 20], g=self.g)
        self.assertEqual(a, experiment("test", [], [-12, 0, 20], g=self.g))
        low, mid, high = [f["errors"] for f in a["frames"]]
        self.assertTrue(low > mid > high == 0)
        self.assertLess(abs(mid / a["bits"] - .1587), .03)

    def test_no_echo_and_wraparound_suppression(self):
        a = np.zeros((16, 32))
        self.assertEqual(peaks(a, 2, self.g), [])
        a[3, 0], a[3, -1], a[10, 8] = 1, .8, .4
        self.assertEqual(peaks(a, 2, self.g), [[3, -16], [10, -8]])

    def test_bounds(self):
        for bad in [Echo(16, 0), Echo(1, 16*self.g.dv), Echo(1, 0, -1), Echo(-1, 0)]:
            with self.assertRaises(ValueError):
                reflect(self.tx, [bad], self.g)
        with self.assertRaises(ValueError):
            experiment("x"*513, [], [0], g=self.g)

    def test_message_cannot_end_script(self):
        html = render(experiment("</script><i>", [], [18], g=self.g))
        self.assertNotIn("</script><i>", html)
        self.assertIn(r"\u003c/script>", html)
        self.assertNotIn("/*FRAME_DATA*/null", html)


if __name__ == "__main__":
    unittest.main()
