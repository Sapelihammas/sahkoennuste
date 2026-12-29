import unittest
import numpy as np
import pandas as pd
from collect_elering_balance import hourly,QUARTER_FROM
from collect_estonia_weather import times_for,FEATURES
from estonia_balance_model import lag_features,HEADS,attach_price,MODEL_FEATURES
from swedish_surplus_prospective import validate,expected,VERSION
from publish_wind_hybrid_shadow import cutoff

class EstoniaBalanceTests(unittest.TestCase):
    def row(self,t,v=600,load=700,renew=200):
        return {'timestamp':int(pd.Timestamp(t).timestamp()),'production':v,'consumption':load,'production_renewable':renew}
    def test_hourly_null_placeholders(self):
        a=pd.Timestamp('2025-11-01T00:00Z')
        rows=[self.row(a)]+[self.row(a+pd.Timedelta(minutes=m),None,None,None) for m in (15,30,45)]
        d=hourly(rows,a,a+pd.Timedelta(hours=1))
        self.assertEqual(len(d),1);self.assertEqual(d.ee_surplus_mw.tolist(),[-100])
    def test_quarter_requires_all_four_and_correct_mean(self):
        a=pd.Timestamp('2026-10-25T00:00Z')
        rows=[self.row(a+pd.Timedelta(minutes=m),v=400+m) for m in (0,15,30,45)]
        d=hourly(rows,a,a+pd.Timedelta(hours=1));self.assertEqual(d.ee_gen_mw.tolist(),[422.5])
        self.assertTrue(hourly(rows[:3],a,a+pd.Timedelta(hours=1)).empty)
        # One top-of-hour value after the verified source switch is not an hourly aggregate.
        self.assertTrue(hourly(rows[:1],a,a+pd.Timedelta(hours=1)).empty)
    def test_conflicting_duplicates_hour_discarded(self):
        a=pd.Timestamp('2026-01-01T00:00Z')
        rows=[self.row(a+pd.Timedelta(minutes=m)) for m in range(0,120,15)]
        rows.append(self.row(a+pd.Timedelta(minutes=15),v=900))
        d=hourly(rows,a,a+pd.Timedelta(hours=2));self.assertEqual(d.target.tolist(),[a+pd.Timedelta(hours=1)])
    def test_vintage_dst_grid(self):
        t=times_for('2026-10-24');self.assertEqual(len(t),121);self.assertEqual(len(t.unique()),121)
    def test_lags_do_not_use_recent_actuals(self):
        t=pd.date_range('2026-01-01',periods=24*180,freq='h',tz='UTC')
        a=pd.DataFrame({'target':t,'ee_load_mw':800.,'ee_gen_mw':500.,'ee_renewable_mw':200.,'ee_nonrenewable_mw':300.,'ee_surplus_mw':-300.})
        f=pd.DataFrame({'origin':[pd.Timestamp('2026-06-01')],'ee_wind_power_proxy':[.5]})
        before=lag_features(f,a)
        b=a.copy();b.loc[b.target>=pd.Timestamp('2026-05-10T21:00Z'),b.columns[1:]]=99999
        pd.testing.assert_frame_equal(before,lag_features(f,b));self.assertEqual(before.ee_renewable_scaled.iloc[0],100)
    def test_no_actuals_in_features(self):
        for fs in HEADS.values():
            self.assertFalse(any(c in fs for c in ('ee_load_mw','ee_gen_mw','ee_surplus_mw','actual','plan')))
    def test_attach_selected_forecast_only(self):
        keys={'origin':[pd.Timestamp('2026-05-01')],'target':[pd.Timestamp('2026-05-02T00:00Z')],'exact_run':[1]}
        f=pd.DataFrame({**keys,'fi_se_net_load_proxy_mw':[5000]})
        p=pd.DataFrame({**keys,'ee_gen_forecast_mw':[400.],'ee_load_forecast_mw':[700.],'ee_component_surplus_forecast_mw':[-300.],'ee_direct_surplus_forecast_mw':[-200.],'ee_surplus_mw':[999999]})
        z=attach_price(f,p,'ee_component_surplus_forecast_mw')
        self.assertEqual(z.fi_se_ee_net_load_proxy_mw.iloc[0],5300)
        self.assertNotIn('ee_surplus_mw',z)
    def test_prospective_real_time_and_fallback(self):
        origin=pd.Timestamp('2026-12-29');gen=pd.Timestamp('2026-12-29T08:40Z')
        rows=[]
        for t in expected(origin):
            date=t.tz_convert('Europe/Helsinki').tz_localize(None).normalize()
            rows.append({'target':t.isoformat(),'date':str(date.date()),'lead':(date-origin).days,'eligible':bool(gen<=cutoff(date)),'control_risk20':.2,'sweden_risk20':.3})
        s={'version':VERSION,'origin':str(origin.date()),'generated_at':gen.isoformat(),'training_through':'2026-12-26','weather_run':'2026-12-28T18:00Z','weather_fallback':True,'thresholds':{'control':.3,'sweden':.3},'hourly':rows}
        self.assertEqual(validate(s),gen)
        s['weather_run']='2026-12-29T00:00Z'
        with self.assertRaises(ValueError):validate(s)
        s['weather_run']='2026-12-28T18:00Z';s['hourly'][0]['eligible']=False
        with self.assertRaises(ValueError):validate(s)

if __name__=='__main__':unittest.main()
