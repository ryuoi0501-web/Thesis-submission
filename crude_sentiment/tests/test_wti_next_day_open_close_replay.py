import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import wti_next_day_open_close_replay as replay


class OpenCloseReplayTests(unittest.TestCase):
    def test_buy_sell_and_flat_share_open_close_prices(self):
        row = {"decision_date": "2023-10-06", "session_date": "2023-10-09"}
        for position in (-1, 0, 1):
            result = replay.trade(row, (80., 81.), 3.3, position)
            self.assertEqual(result["decision_date"], "2023-10-09")
            self.assertAlmostEqual(result["gross_usd"], 1000 * position)
            self.assertAlmostEqual(result["cost_usd"], 53.13 * abs(position))
            self.assertAlmostEqual(result["net_usd"], 1000 * position - 53.13 * abs(position))

    def test_bars_are_matched_by_session_and_missing_or_duplicates_are_rejected(self):
        dates = {"2023-10-06", "2023-10-09"}
        rows = "Date,Open,Close\n2023-10-09,80.000002,79\n2023-10-06,77,81\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bars.csv"
            path.write_text(rows, encoding="utf-8")
            self.assertEqual(replay.read_bars(path, dates)["2023-10-09"], (80., 79.))
            with self.assertRaisesRegex(ValueError, "Missing OHLC sessions: 2023-10-10"):
                replay.read_bars(path, dates | {"2023-10-10"})
            path.write_text(rows + "2023-10-09,77,80\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate OHLC session: 2023-10-09"):
                replay.read_bars(path, dates)

    def test_frozen_positions_and_zero_gap_reproduce_previous_close_to_close_pnl(self):
        _, baseline, groups, _ = replay.load_signals()
        calendar = groups["ridge", "price_only"]
        bars = {row["session_date"]: (row["reference_close"], row["next_close"]) for row in calendar}
        result = replay.evaluate(groups, bars, baseline)
        self.assertEqual(result["eligible_sessions"], 128)
        self.assertEqual(result["execution_span"], ["2023-10-03", "2024-04-05"])
        self.assertEqual(result["close_matches_eia_to_cent"], 128)
        for (model, name), group in groups.items():
            report = result["models"][model][name]
            stats = report["trading"]["3.3"]
            self.assertEqual(stats["trade_count"], sum(row["signal"] != 0 for row in group))
            self.assertAlmostEqual(report["removed_signed_overnight_gross_usd"], 0.)
            self.assertAlmostEqual(report["difference_in_net_usd"], 0.)


if __name__ == "__main__":
    unittest.main()
