"""Synthetic tests only, never raw restricted market data."""
import tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from spike_outage_research import qualifies,f1
from residual_demand_research import hourly_mw,attach_measurements

class SpikeResearchTests(unittest.TestCase):
    def test_gate_requires_ranking_calibration_and_alert_quality(self):
        base={'brier':.1,'average_precision':.4,'precision':.5,'recall':.5}
        self.assertTrue(qualifies(base,dict(base,average_precision=.45,brier=.09)))
        self.assertFalse(qualifies(base,dict(base,average_precision=.45,brier=.11)))
        self.assertFalse(qualifies(base,dict(base,average_precision=.45,recall=.3)))
        self.assertFalse(qualifies(base,dict(base,average_precision=.405)))
        self.assertEqual(f1(dict(base,recall=0)),0)

    def test_interval_weighting_and_incomplete_hours(self):
        rows=[('2026-01-01T00:00Z','2026-01-01T01:00Z',300),
              ('2026-01-01T01:00Z','2026-01-01T01:30Z',200),
              ('2026-01-01T01:30Z','2026-01-01T01:45Z',400),
              ('2026-01-01T01:45Z','2026-01-01T02:00Z',600),
              ('2026-01-01T02:00:01Z','2026-01-01T02:15:01Z',700),
              ('2026-01-01T02:15Z','2026-01-01T02:30Z',700)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.csv';pd.DataFrame(rows,columns=['startTime','endTime','value']).to_csv(p,index=False)
            result=hourly_mw(p)
        self.assertEqual(result.iloc[0],300);self.assertEqual(result.iloc[1],350);self.assertTrue(np.isnan(result.iloc[2]))

    def test_overlap_excludes_incomplete_hour(self):
        rows=[('2026-01-01T00:00Z','2026-01-01T01:00Z',300),('2026-01-01T00:30Z','2026-01-01T00:45Z',900),('2026-01-01T01:00Z','2026-01-01T02:00Z',400)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.csv';pd.DataFrame(rows,columns=['startTime','endTime','value']).to_csv(p,index=False)
            result=hourly_mw(p)
        self.assertTrue(np.isnan(result.iloc[0]));self.assertEqual(result.iloc[1],400)

    def test_wind_proxy_never_sees_current_or_future_day(self):
        t=pd.date_range('2026-01-01','2026-05-01',freq='h',tz='UTC')
        wind=pd.Series(100.,index=t);load=pd.Series(1000.,index=t)
        origin=pd.Timestamp('2026-04-15');cutoff=origin.tz_localize('Europe/Helsinki').tz_convert('UTC')
        wind.loc[cutoff:]=9999.
        df=pd.DataFrame({'origin':[origin],'target':[cutoff+pd.Timedelta(days=1)]})
        row=attach_measurements(df,load,wind).iloc[0]
        self.assertEqual(row.wind_recent_p95,100);self.assertEqual(row.wind_actual,9999)

if __name__=='__main__':unittest.main()
