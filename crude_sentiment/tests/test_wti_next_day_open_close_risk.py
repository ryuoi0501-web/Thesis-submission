"""Check finite-sample boundaries of the empirical tail risk estimates."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from wti_next_day_open_close_risk import tail_losses


class TailLossTests(unittest.TestCase):
    def test_twenty_days_put_only_the_largest_loss_in_es(self):
        pnl = -np.arange(1., 21.)
        var, es = tail_losses(pnl)
        self.assertEqual(var, 19.)
        self.assertEqual(es, 20.)

    def test_128_days_include_fractional_seventh_loss(self):
        pnl = np.zeros(128)
        pnl[:7] = [-70, -60, -50, -40, -30, -20, -10]
        var, es = tail_losses(pnl)
        self.assertEqual(var, 10.)
        self.assertAlmostEqual(es, (270 + 0.4 * 10) / 6.4)
