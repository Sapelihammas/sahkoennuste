import unittest
from unittest.mock import patch
import sys
import types
import pandas as pd
import numpy as np
from publish_forecast_v2 import target_hours, build_features, validate, TZ


class Tests(unittest.TestCase):
    def test_calendar_dst(self):
        for origin, expected in [("2026-12-27T09:00Z", 120), ("2027-03-26T09:00Z", 119),
                                 ("2027-10-29T09:00Z", 121)]:
            idx = target_hours(pd.Timestamp(origin))
            self.assertEqual(len(idx), expected)
            self.assertEqual(idx.tz_convert(TZ)[0].hour, 0)
            self.assertTrue((idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all())
            self.assertEqual(len(set(idx.tz_convert(TZ).date)), 5)

    def test_lags_and_weather(self):
        origin = pd.Timestamp("2026-12-27T09:00Z")
        idx = target_hours(origin)[:24]
        hist_idx = pd.date_range(origin - pd.Timedelta(days=17), origin - pd.Timedelta(hours=1), freq="h")
        hist = pd.DataFrame({"price": np.arange(len(hist_idx), dtype=float)}, index=hist_idx)
        weather = pd.DataFrame({"temperature_2m_Vaasa": np.ones(len(idx))}, index=idx)
        fake_holidays = types.SimpleNamespace(Finland=lambda **kwargs: set())
        with patch.dict(sys.modules, {"holidays": fake_holidays}):
            f = build_features(hist, weather, idx, 48)
        self.assertEqual(f.iloc[0]["price_lag_48"], hist.loc[idx[0] - pd.Timedelta(hours=48), "price"])
        self.assertEqual(f.iloc[0]["price_lag_336"], hist.loc[idx[0] - pd.Timedelta(hours=336), "price"])
        self.assertEqual(f.iloc[0]["temperature_2m_forecast_Vaasa"], 1)
        self.assertTrue(f["price_mean_168"].notna().all())
        self.assertEqual(f.iloc[0]["hour"], 0)

    def test_validation(self):
        origin = pd.Timestamp("2026-12-27T09:00Z")
        rows = [{"start": t.isoformat(), "end": (t + pd.Timedelta(hours=1)).isoformat(),
                 "price": 5, "lower": 1, "upper": 9} for t in target_hours(origin)]
        data = {"forecast_hourly": rows, "historical_test": [1, 2, 3, 4, 5]}
        validate(data, origin)
        rows.pop()
        with self.assertRaises(ValueError):
            validate(data, origin)


if __name__ == "__main__":
    unittest.main()
