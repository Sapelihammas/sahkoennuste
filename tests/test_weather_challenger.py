import unittest
import numpy as np
import pandas as pd
from collect_gfs_runs import CITIES,expected_targets,parse_run,latest_issue
from train_weather_challenger import price_context,calendar_context,split,improvement_gate
from evaluate_weather_challenger import published_cutoff,rows_for

class WeatherTests(unittest.TestCase):
    def payload(self,day):
        t=pd.date_range(pd.Timestamp(day),periods=384,freq="h")
        return [{"latitude":lat,"longitude":lon,"hourly_units":{"wind_speed_100m":"m/s"},
                 "hourly":{"time":[x.isoformat() for x in t],"temperature_2m":[5.]*384,
                     "wind_speed_100m":[8.]*384,"shortwave_radiation":[20.]*384}}
                for lat,lon in CITIES.values()]
    def test_exact_run_dst_and_time(self):
        day="2026-10-24";data=parse_run(self.payload(day),day)
        self.assertEqual(len(data),14*24+1)
        self.assertEqual((data.lead==1).sum(),25)
        self.assertEqual(int(data.lead.max()),14)
        self.assertTrue(pd.DatetimeIndex(data.target).equals(expected_targets(day)))
        self.assertTrue(np.isfinite(data.wind_proxy).all())
        with self.assertRaises(ValueError):parse_run(self.payload("2026-10-23"),day)
        spring=parse_run(self.payload("2027-03-27"),"2027-03-27")
        self.assertEqual((spring.lead==1).sum(),23)
    def test_missing_weather_rejected(self):
        data=self.payload("2026-12-10")
        data[0]["hourly"]["wind_speed_100m"][50]=None
        with self.assertRaises(ValueError):parse_run(data,"2026-12-10")
    def test_issue_buffer(self):
        self.assertEqual(str(latest_issue(pd.Timestamp("2026-12-27 07:59",tz="UTC"))),"2026-12-26")
        self.assertEqual(str(latest_issue(pd.Timestamp("2026-12-27 08:00",tz="UTC"))),"2026-12-27")
    def test_no_future_prices(self):
        origin=pd.Timestamp("2026-10-24");t=pd.date_range("2025-01-01","2026-10-30",freq="D")
        day=pd.Series(3.,index=t);idx=pd.date_range("2025-01-01","2026-10-30",freq="h",tz="UTC")
        actual=pd.Series(3.,index=idx)
        c1,h1,s1=price_context(actual,day)
        day.loc[origin:]=999.
        actual.loc[actual.index>=origin.tz_localize("Europe/Helsinki").tz_convert("UTC")]=999.
        c2,h2,s2=price_context(actual,day)
        row=c1[c1.origin==origin]
        pd.testing.assert_frame_equal(row,c2[c2.origin==origin])
        pd.testing.assert_frame_equal(h1[h1.origin==origin],h2[h2.origin==origin])
        sample=pd.DataFrame({"origin":[origin],"lead":[14]})
        f1=calendar_context(sample,pd.Series([origin+pd.Timedelta(days=14)]),c1,s1)
        f2=calendar_context(sample,pd.Series([origin+pd.Timedelta(days=14)]),c2,s2)
        pd.testing.assert_frame_equal(f1,f2)
    def test_split_target_embargo(self):
        issue=pd.Timestamp("2026-12-27")
        origins=pd.date_range("2024-01-01",issue-pd.Timedelta(days=1),freq="D")
        df=pd.DataFrame({"origin":origins,"date":origins+pd.Timedelta(days=6),"exact_run":1})
        tr,val,tf,te,v,t=split(df,issue)
        self.assertLess(tr.date.max(),v)
        self.assertLess(val.date.max(),t)
        self.assertLess(tf.date.max(),t)
        self.assertGreaterEqual(te.origin.min(),t)
    def test_published_targets_not_scored(self):
        # Challenger issued at 12:01 local time on Dec 27: too late for Dec 28,
        # but eligible for Dec 29. Prices must also be fully realised.
        r1={"lead":1,"start":"2026-12-28T00:00:00Z","price":3}
        r2={"lead":2,"start":"2026-12-29T00:00:00Z","price":3}
        v1=dict(r1,day=1);v2=dict(r2,day=2)
        s={"origin":"2026-12-27","challenger_updated":"2026-12-27T10:01:00Z",
            "v2_updated":"2026-12-27T06:30:00Z","extended_updated":None,
            "challenger_hourly":[r1,r2],"v2_hourly":[v1,v2],"challenger_days":[],"extended_days":[]}
        actual=pd.Series([1.,2.],index=pd.to_datetime([r1["start"],r2["start"]],utc=True))
        out=rows_for(s,actual,pd.Series(dtype=float),pd.Timestamp("2026-12-30T12:00Z"))
        self.assertEqual(len(out),1);self.assertEqual(out[0]["lead"],2)
    def test_historical_gate(self):
        self.assertTrue(improvement_gate({"mae":5,"rmse":8},{"mae":4.8,"rmse":7.9}))
        self.assertFalse(improvement_gate({"mae":5,"rmse":8},{"mae":4.8,"rmse":8.1}))
if __name__=="__main__":unittest.main()
