import unittest
import numpy as np
import pandas as pd
from collect_esett_sweden import validate
from swedish_surplus_model import attach_lags,attach_price,features,PREDICTIONS,SURPLUS
from swedish_surplus_direct import DS
from swedish_surplus_research import paired_day_bootstrap

class SwedishSurplusTests(unittest.TestCase):
    def setUp(self):
        self.start=pd.Timestamp('2026-10-25T00:00Z')
        self.end=self.start+pd.Timedelta(hours=1)
    def test_consumption_sign_and_hour_unit(self):
        data=[dict(timestampUTC=str(self.start),mba='SE1,SE2',total=-1200,metered=-1000,profiled=-200,flex=0)]
        result=validate(data,'se_north','load',self.start,self.end)
        self.assertEqual(result.load_mw.tolist(),[1200])
    def test_production_sum_and_wind_offshore(self):
        data=[dict(timestampUTC=str(self.start),mba='SE3,SE4',total=1500,hydro=100,nuclear=800,solar=0,thermal=100,wind=450,windOffshore=50,energyStorage=0,other=0)]
        d=validate(data,'se_south','production',self.start,self.end)
        self.assertEqual(d.wind_mw.tolist(),[500]);self.assertEqual(d.nonwind_mw.tolist(),[1000])
        data[0]['total']=1600
        self.assertTrue(validate(data,'se_south','production',self.start,self.end).empty)
    def test_duplicate_and_wrong_area_fail(self):
        r=dict(timestampUTC=str(self.start),mba='SE1,SE2',total=-1200,metered=-1000,profiled=-200,flex=0)
        with self.assertRaises(ValueError):validate([r,r],'se_north','load',self.start,self.end)
        with self.assertRaises(ValueError):validate([r],'se_south','load',self.start,self.end)
    def test_delayed_lags_unaffected_by_recent_actuals(self):
        t=pd.date_range('2026-01-01',periods=24*180,freq='h',tz='UTC')
        a=pd.DataFrame({'target':t})
        for g in ('se_north','se_south'):
            for k in ('load','wind','nonwind'):a[f'{g}_{k}_mw']=1000.
        f=pd.DataFrame({'origin':[pd.Timestamp('2026-06-01')],'se_north_wind':[.5],'se_south_wind':[.25]})
        before=attach_lags(f,a)
        b=a.copy();b.loc[b.target>=pd.Timestamp('2026-05-10T21:00Z'),b.columns[1:]]=99999
        pd.testing.assert_frame_equal(before,attach_lags(f,b))
        self.assertEqual(before.se_north_wind_scaled.iloc[0],500)
    def test_price_features_only_predicted_balances(self):
        base=pd.DataFrame({'origin':[pd.Timestamp('2026-06-01')],'target':[pd.Timestamp('2026-06-02T00:00Z')],'exact_run':[1],'predicted_net_load_mw':[5000.]})
        p=base[['origin','target','exact_run']].copy()
        for c in PREDICTIONS:p[c]=1000.
        for c in SURPLUS:p[c]=100.
        p['se_surplus_forecast_mw']=200
        p['se_north_wind_mw']=999999 # actual label must not be joined
        z=attach_price(base,p)
        self.assertEqual(z.fi_se_net_load_proxy_mw.iloc[0],4800)
        self.assertNotIn('se_north_wind_mw',z)
    def test_bootstrap_paired_delivery_days(self):
        t=pd.date_range("2026-10-25T00:00Z",periods=3,freq="D")
        a=pd.DataFrame({"origin":t.tz_localize(None).normalize()-pd.Timedelta(days=1),"target":t,"date":t.tz_localize(None).normalize(),"actual":[25.,25.,25.],"risk20":[.6,.6,.6]})
        b=a.copy();b["risk20"]=[.7,.7,.7]
        x=paired_day_bootstrap(a,b,.5,.5,draws=30)
        self.assertEqual(x["recall_delta_pp"],[0.,0.,0.]);self.assertEqual(x["distinct_days"],3)
        with self.assertRaises(ValueError):paired_day_bootstrap(a,b.iloc[:-1],.5,.5,draws=30)

    def test_direct_surplus_label_not_predictor(self):
        self.assertNotIn('se_actual_surplus_mw',DS)

    def test_no_actual_columns_in_model_features(self):
        for g in ('se_north','se_south'):
            for k in ('load','wind','nonwind'):
                self.assertFalse(any(c in features(g,k) for c in (f'{g}_{k}_mw','actual','target','date','load_actual','wind_actual')))

if __name__=='__main__':unittest.main()
