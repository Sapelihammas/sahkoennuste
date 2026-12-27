import unittest,tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from ensemble_research import FIXED,event_metrics,risk_threshold,weights_prediction
from publish_ensemble_shadow import assemble,settled_rows,snapshot,summarize
from forecast_extended import TZ,VAT

def fixture(origin="2026-03-28",issued="2026-03-28T08:30:00Z"):
    d=pd.Timestamp(origin);start=d.tz_localize(TZ)+pd.DateOffset(days=1)
    times=pd.date_range(start,d.tz_localize(TZ)+pd.DateOffset(days=6),freq="h",inclusive="left").tz_convert("UTC")
    v=[];n=[]
    for t in times:
        lead=(t.tz_convert(TZ).date()-d.date()).days
        r={"start":t.isoformat(),"end":(t+pd.Timedelta(hours=1)).isoformat()}
        v.append(dict(r,day=lead,price=10.));n.append(dict(r,lead=lead,price=6.))
    config={"version":"test","nordic_weight_by_lead":FIXED,"validation_weighted_by_lead":{i:.5 for i in range(1,6)},
            "spike_price_snt_kwh_incl_vat":20.,"risk_alert_probability":.15}
    return {"updated":issued,"forecast_hourly":v},{"updated":issued,"origin":origin,"hourly":n},dict.fromkeys(times,.2),config

class TestEnsemble(unittest.TestCase):
    def test_dst_and_weights(self):
        v,n,r,c=fixture()
        obj=assemble(v,n,r,c,"2026-03-28T08:45:00Z",.1)
        self.assertEqual(len(obj["hourly"]),119)
        self.assertEqual([x["price"] for x in obj["hourly"] if x["lead"]==1],[10.]*23)
        self.assertTrue(all(x["price"]==7 for x in obj["hourly"] if x["lead"]==5))
        self.assertTrue(all(x["validation_weighted_price"]==8 for x in obj["hourly"]))
        self.assertTrue(all(x["spike_alert"] for x in obj["hourly"]))
    def test_stale_mismatch_and_nonfinite(self):
        v,n,r,c=fixture();v["updated"]="2026-03-27T23:59:00Z" # 01:59 Finnish time same issue
        v["updated"]="2026-03-27T20:00:00Z"
        with self.assertRaises(ValueError):assemble(v,n,r,c,"2026-03-28T08:45:00Z",.1)
        v,n,r,c=fixture();v["forecast_hourly"][0]["day"]=2
        with self.assertRaises(ValueError):assemble(v,n,r,c,"2026-03-28T08:45:00Z",.1)
        v,n,r,c=fixture();r[next(iter(r))]=float("nan")
        with self.assertRaises(ValueError):assemble(v,n,r,c,"2026-03-28T08:45:00Z",.1)
    def test_late_cutoff_and_completed_dates(self):
        v,n,r,c=fixture(issued="2026-03-28T12:15:00Z") # after Finnish noon
        obj=assemble(v,n,r,c,"2026-03-28T12:30:00Z",.1)
        a=pd.Series(25/VAT,index=list(r))
        rows=settled_rows(obj,a,pd.Timestamp("2026-03-31T08:00:00Z"))
        self.assertEqual(len(rows),24)
        self.assertTrue(all(x["lead"]==2 for x in rows))
        self.assertEqual(summarize(pd.DataFrame(rows),c)["status"],"collecting")
    def test_snapshot_immutable(self):
        v,n,r,c=fixture();obj=assemble(v,n,r,c,"2026-03-28T08:45:00Z",.1)
        with tempfile.TemporaryDirectory() as t:
            p=snapshot(obj,Path(t));original=p.read_bytes()
            obj["hourly"][0]["price"]=999
            snapshot(obj,Path(t));self.assertEqual(original,p.read_bytes())
    def test_probability_metrics(self):
        m=event_metrics([0,1,1,0],[.1,.8,.2,.6],.5)
        self.assertEqual((m["true_positive"],m["false_positive"],m["false_negative"]),(1,1,1))
        self.assertEqual(m["precision"],.5)
        self.assertEqual(risk_threshold(np.array([0,1]),np.array([.1,.8])),.5)

if __name__=="__main__":unittest.main()
