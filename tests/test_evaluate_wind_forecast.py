import tempfile,unittest
from pathlib import Path
import pandas as pd
from evaluate_wind_forecast import evaluate,forecast_hours,candidates

class WindSnapshotTests(unittest.TestCase):
    def test_select_latest_before_cutoff_and_complete_hours(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);s=p/'snapshots';s.mkdir();t=pd.date_range('2026-12-02T00:00Z',periods=7,freq='15min')
            for i,h in enumerate([5,7,9]):
                ts=pd.Timestamp(f'2026-12-01T{h:02d}:00Z');pd.DataFrame({'retrieved_at':ts,'target':t,'wind_mw':1000+100*i}).to_csv(s/(ts.strftime('%Y%m%dT%H%M%S%fZ')+'.csv'),index=False)
            history=p/'actual.csv';pd.DataFrame({'startTime':[t[0],t[4]],'endTime':[t[4],t[4]+pd.Timedelta(hours=1)],'value':[1000,2000]}).to_csv(history,index=False)
            r=evaluate(s,history,'2026-12-03T08:00Z');self.assertEqual(r['selected_issue_days'],1);self.assertEqual(r['all']['n'],1);self.assertEqual(r['all']['mae_mw'],100);self.assertEqual(r['all']['bias_mw'],100)
            self.assertEqual(r['status'],'collecting');self.assertEqual(r['by_lead']['2']['n'],0)
    def test_future_and_unsettled_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);s=p/'s';s.mkdir();t=pd.date_range('2026-12-02T00:00Z',periods=4,freq='15min');ts=pd.Timestamp('2026-12-01T07:00Z')
            pd.DataFrame({'retrieved_at':ts,'target':t,'wind_mw':1000}).to_csv(s/(ts.strftime('%Y%m%dT%H%M%S%fZ')+'.csv'),index=False)
            a=p/'a.csv';pd.DataFrame({'startTime':[t[0]],'endTime':[t[0]+pd.Timedelta(hours=1)],'value':[1000]}).to_csv(a,index=False)
            self.assertEqual(evaluate(s,a,'2026-12-02T02:00Z')['all']['n'],0)
            self.assertEqual(evaluate(s,a,'2026-12-02T04:00Z')['all']['n'],1)
    def test_bad_receipt_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'wrong.csv';ts=pd.Timestamp('2026-12-01T07:00Z');pd.DataFrame({'retrieved_at':[ts+pd.Timedelta(hours=1)],'target':[pd.Timestamp('2026-12-02T00:00Z')],'wind_mw':[1000]}).to_csv(p,index=False)
            with self.assertRaises(ValueError):forecast_hours(p,ts,ts.normalize())

if __name__=='__main__':unittest.main()
