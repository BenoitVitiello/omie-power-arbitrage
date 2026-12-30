import gzip
import unittest
from hashlib import sha256

import numpy as np
import pandas as pd

from experiment import history, positions, settle
from fetch import EXTRA, PANEL, ZONE, parse
from models import correct_spread, regime


class MarketTests(unittest.TestCase):
    def test_spain_is_last_and_zero_is_a_price(self):
        raw = b"MARGINALPIBC;\n2026;02;01;1;8;-2;\n2026;02;01;2;9;0;\n*"
        self.assertEqual(parse(raw, "marginalpibc", "20260201", 2), [-2, 0])
        self.assertTrue(np.isnan(parse(b"MARGINALPIBC;\n*", "marginalpibc", "20260201", 2)).all())
        with self.assertRaises(ValueError):
            parse(raw, "marginalpibc", "20260201", 96)

    def test_panel(self):
        digest = sha256(gzip.decompress(PANEL.read_bytes())).hexdigest()
        self.assertEqual(digest, "6abb4707b256cbad9fe004cd118ba5767cea25ac453a241bca1281824b30004a")
        data = pd.read_csv(PANEL, index_col=0, parse_dates=True).tz_convert(ZONE)
        expected = pd.date_range("2025-10-01", "2026-12-01", tz=ZONE, freq="15min", inclusive="left")
        self.assertTrue(data.index.equals(expected))
        self.assertEqual(len(data.loc["2026-03-29"]), 92)
        self.assertEqual(len(data.loc["2026-10-25"]), 100)
        self.assertEqual(data.ida1.fillna(data.ida2).isna().sum(), 96)

    def test_december_is_a_separate_complete_window(self):
        digest = sha256(gzip.decompress(EXTRA.read_bytes())).hexdigest()
        self.assertEqual(digest, "71eb32bb4a0203e1afd93c7527d767c18c429b24cb2c88aa6370b225936c2542")
        data = pd.read_csv(EXTRA, index_col=0, parse_dates=True).tz_convert(ZONE)
        expected = pd.date_range("2026-12-01", "2026-12-29", tz=ZONE, freq="15min", inclusive="left")
        self.assertTrue(data.index.equals(expected))
        self.assertTrue(data.ida1.fillna(data.ida2).notna().all())

    def test_history_never_uses_target_day(self):
        index = pd.date_range("2026-03-22", "2026-04-02", tz=ZONE, freq="15min")
        da = pd.Series(np.arange(len(index), dtype=float), index=index)
        before = history(da)
        da.loc["2026-03-30":] = -999
        selected = index.strftime("%Y-%m-%d") == "2026-03-30"
        np.testing.assert_array_equal(history(da)[selected], before[selected])
        self.assertEqual(before[selected][8, -1, 0], da.loc["2026-03-29 01:45"])

    def test_matching_by_day_and_side(self):
        signal = np.array([3, 5, -8, -3, 4, 2, -2])
        ae = np.array([1, 0, 0, -1, 0, 1, -1])
        adjusted = np.array([4, -10, 50, -3, 10, 20, -20])
        trades = positions(signal, ae, ae, np.array([0, 0, 0, 0, 1, 1, 1]), adjusted)
        self.assertEqual(trades["Ridge + AE errors"].tolist(), [1, 0, 0, -1, 0, 0, 0])
        self.assertEqual(trades["Matched size"].tolist(), [0, 1, -1, 0, 0, 0, 0])
        self.assertEqual(regime(signal).tolist(), [1, 1, -1, -1, 1, 0, 0])

    def test_correction_uses_relative_errors_and_only_past_labels(self):
        mse = np.array([[1., 2, 3], [3, 1, 2], [4, 2, 1], [1, 3, 2]])
        forecast = np.array([1., 2, 3, 4])
        observed = np.array([-1., 5])
        valid = np.array([True, True, False, False])
        result = correct_spread(mse, forecast, valid, observed)
        scaled = correct_spread(mse * 10, forecast, valid, observed)
        np.testing.assert_allclose(scaled, result)
        mse[-1] = [50, 1, 5]
        forecast[-1] = 100
        np.testing.assert_allclose(correct_spread(mse, forecast, valid, observed)[:3], result[:3])

    def test_direction_cost_and_first_day_loss(self):
        trades = pd.DataFrame({"rule": [1, -1, 0]})
        days, fallback = np.array([0, 1, 1]), np.array([False, True, False])
        summary, daily = settle(trades, np.array([-4, -8, 100]), days, fallback)
        np.testing.assert_allclose(daily.rule, [-1.125, 1.875])
        self.assertEqual(summary.loc["rule", "max_drawdown_eur"], 1.125)
        self.assertEqual(summary.loc["rule", "ida2_contribution_eur"], 1.875)
        with self.assertRaises(ValueError):
            settle(trades, np.array([np.nan, 0, 0]), days, fallback)
