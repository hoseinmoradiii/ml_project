import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feature_engineering.macro import _monthly_from_daily
from feature_engineering.panel import _add_lags_rolling_seasonal, _max_gap_months, _month_index, _ym_from_month_index


class TestFeatureEngineeringHelpers(unittest.TestCase):
    def test_month_index_roundtrip(self):
        for ym in [139701, 139712, 140201, 140212]:
            mi = int(_month_index(np.array([ym]))[0])
            self.assertEqual(_ym_from_month_index(mi), ym)

    def test_max_gap_months(self):
        ym = pd.Series([139701, 139702, 139703, 139706, 139707])
        self.assertEqual(_max_gap_months(ym), 2)

    def test_macro_monthly_uses_jalali_day_aggregation(self):
        daily = pd.DataFrame({
            "year": [1397, 1397, 1397],
            "month": [1, 1, 1],
            "day": [1, 2, 3],
            "usd_mkt": [10.0, 20.0, 30.0],
        })
        monthly = _monthly_from_daily(daily, [{"out": "usd_mkt"}])
        row = monthly.iloc[0]
        self.assertEqual(row["ym"], 139701)
        self.assertAlmostEqual(row["usd_mkt_mean"], 20.0)
        self.assertAlmostEqual(row["usd_mkt_eom"], 30.0)
        self.assertAlmostEqual(row["usd_mkt_std"], 10.0)
        self.assertAlmostEqual(row["usd_mkt_cv"], 0.5)
        self.assertAlmostEqual(row["usd_mkt_range_pct"], 1.0)


class TestLeakageSafety(unittest.TestCase):
    def _panel(self, log_uv):
        n = len(log_uv)
        return pd.DataFrame({
            "industry_id": "chemicals_petrochem",
            "flow": "import",
            "hs_heading": "2901",
            "hs_chapter": "29",
            "year": [1397 + (i // 12) for i in range(n)],
            "month": [(i % 12) + 1 for i in range(n)],
            "ym": [139701 + i for i in range(n)],
            "mi": list(range(n)),
            "log_uv_weighted_usd": log_uv,
            "dlog_uv_1m": np.concatenate([[np.nan], np.diff(log_uv)]),
            "log_total_value_usd": np.log(np.arange(1, n + 1)),
            "log_total_weight_kg": np.log(np.arange(1, n + 1)),
            "hhi_country": 0.5,
            "dlog_usd_mkt_1m": 0.01,
            "dlog_brent_1m": np.nan,
            "fx_market_to_customs_log_gap": 0.1,
            "total_weight_kg": np.arange(1, n + 1, dtype=float),
        })

    def test_future_values_do_not_change_past_features(self):
        cfg = {"lags_months": [1, 2, 3, 6], "rolling_windows_months": [3, 6], "fx_volatility_window_months": 3}
        base = self._panel(np.arange(12, dtype=float) + 1.0)
        changed = self._panel(np.arange(12, dtype=float) + 1.0)
        changed.loc[changed.index[-1], "log_uv_weighted_usd"] *= 10.0

        f1 = _add_lags_rolling_seasonal(base.copy(), cfg)
        f2 = _add_lags_rolling_seasonal(changed.copy(), cfg)
        pd.testing.assert_series_equal(f1.iloc[5], f2.iloc[5], check_dtype=False)

    def test_uv_roll_mean_excludes_current_month(self):
        cfg = {"lags_months": [1], "rolling_windows_months": [3], "fx_volatility_window_months": 3}
        panel = self._panel(np.array([1.0, 2.0, 3.0, 4.0]))
        out = _add_lags_rolling_seasonal(panel, cfg)
        self.assertAlmostEqual(out.loc[3, "uv_roll_mean_3m"], 2.0)


if __name__ == "__main__":
    unittest.main()
