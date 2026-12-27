import unittest
import numpy as np
import pandas as pd
from forecast_extended import local_daily, daily_features, month_features, LEADS, TZ

class ExtendedTest(unittest.TestCase):
    def test_dst_and_missing_price(self):
        for day,hours in [("2026-03-29",23),("2026-10-25",25)]:
            start=pd.Timestamp(day,tz=TZ)
            end=start+pd.DateOffset(days=1)
            idx=pd.date_range(start,end,freq="15min",inclusive="left").tz_convert("UTC")
            self.assertEqual(len(idx),hours*4)
            df=pd.DataFrame({"startTime":idx,"price_excl_vat":np.ones(len(idx))*3})
            self.assertEqual(local_daily(df,end.tz_convert("UTC")).iloc[0],3)
            self.assertTrue(pd.isna(local_daily(df.iloc[:-1],end.tz_convert("UTC")).iloc[0]))
    def test_no_future_information(self):
        idx=pd.date_range("2024-01-01","2026-12-31",freq="D")
        s=pd.Series(np.arange(len(idx),dtype=float),index=idx)
        origin=pd.Timestamp("2026-06-01")
        a=daily_features(s,[origin])
        b=daily_features(s.loc[:origin-pd.Timedelta(days=1)],[origin])
        pd.testing.assert_frame_equal(a.drop(columns="actual"),b.drop(columns="actual"))
        self.assertEqual(a.lead.tolist(),list(LEADS))
    def test_month_origin(self):
        idx=pd.date_range("2023-01-01","2026-12-01",freq="MS")
        s=pd.Series(np.arange(len(idx),dtype=float),index=idx)
        origin=pd.Timestamp("2026-06-01")
        a=month_features(s,origin);b=month_features(s.loc[s.index<origin],origin)
        for x,y in zip(a,b):
            x.pop("actual");y.pop("actual")
            self.assertEqual(x,y)
        self.assertEqual(a[0]["target"],pd.Timestamp("2026-07-01"))

if __name__=="__main__":
    unittest.main()
