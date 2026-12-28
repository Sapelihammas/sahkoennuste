import json,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from collect_regional_wind_weather import expected
from publish_wind_hybrid_shadow import cutoff
from wind_price_shadow import validate,evaluate,wind_features,score

class WindPriceTests(unittest.TestCase):
    def snapshots(self):
        origin=pd.Timestamp('2026-12-01')
        wind_time=pd.Timestamp('2026-12-01T09:00Z')
        price_time=pd.Timestamp('2026-12-01T10:00Z')
        h=[];p=[];d=[]
        for t in expected(origin):
            date=t.tz_convert('Europe/Helsinki').tz_localize(None).normalize();lead=(date-origin).days
            row={'target':t.isoformat(),'date':str(date.date()),'lead':lead,'own_mw':1200.,'wind_mw':1000. if lead<=2 else 1200.,'fingrid_weight':.5 if lead<=2 else 0.}
            h.append(dict(row,fingrid_mw=800. if lead<=2 else None,lower_mw=500.,upper_mw=1500.,price_eligible=wind_time<=cutoff(date)))
            p.append(dict(row,own_price=10.,hybrid_price=20.,own_risk20=.2,hybrid_risk20=.7,price_eligible=price_time<=cutoff(date)))
        for lead in range(6,15):
            date=origin+pd.Timedelta(days=lead);d.append({'date':str(date.date()),'lead':lead,'wind_mw':1000.,'lower_mw':500.,'upper_mw':1500.,'price_eligible':wind_time<=cutoff(date)})
        wind={'origin':str(origin.date()),'generated_at':wind_time.isoformat(),'operator_retrieved_at':'2026-12-01T07:00Z','hourly':h,'daily':d}
        price={'origin':wind['origin'],'wind_generated_at':wind['generated_at'],'generated_at':price_time.isoformat(),'hourly':p}
        return wind,price

    def test_require_both_predictions_before_cutoff(self):
        w,p=self.snapshots();self.assertTrue(w['hourly'][0]['price_eligible']);self.assertFalse(p['hourly'][0]['price_eligible'])
        self.assertEqual(validate(p,w),pd.Timestamp(p['generated_at']))
        p['hourly'][0]['price_eligible']=True
        with self.assertRaises(ValueError):validate(p,w)

    def test_summary_excludes_late_forecasts_and_no_operator_days(self):
        w,p=self.snapshots()
        with tempfile.TemporaryDirectory() as td:
            a=Path(td,'wind');b=Path(td,'price');a.mkdir();b.mkdir()
            (a/'2026-12-01.json').write_text(json.dumps(w));(b/'2026-12-01.json').write_text(json.dumps(p))
            ix=pd.DatetimeIndex(pd.to_datetime([h['target'] for h in p['hourly']],utc=True))
            actual=pd.Series(25/1.255,index=ix)
            r=evaluate(actual,ix[-1]+pd.Timedelta(hours=3),b,a)
            self.assertEqual(r['by_lead']['1']['all_eligible_n'],0)
            q=r['by_lead']['2']['paired_operator_day'];self.assertEqual(q['own']['n'],24);self.assertAlmostEqual(q['own']['spike_mae'],15)
            self.assertAlmostEqual(q['hybrid']['spike_mae'],5)
            self.assertEqual(r['by_lead']['3']['paired_operator_day']['own']['n'],0)
            self.assertEqual(r['status'],'collecting')

    def test_feature_shapes_do_not_cross_origin(self):
        origin=pd.Timestamp('2026-12-01')
        t=expected(origin)[:24]
        d=pd.DataFrame({'origin':origin,'date':pd.Timestamp('2026-12-02'),'target':t,'wind_recent_p95':3000.,'own_mw':np.arange(24.)*100,'hybrid_mw':np.arange(24.)*200})
        a=wind_features(d,'own_mw');b=wind_features(d,'hybrid_mw')
        self.assertTrue(np.isnan(a.wind_ramp.iloc[0]));self.assertEqual(a.wind_ramp.iloc[1],100)
        self.assertEqual(b.wind_day_mean.iloc[1],2*a.wind_day_mean.iloc[1]);self.assertEqual(b.wind_day_min.iloc[0],0)
        self.assertTrue(wind_features(d.iloc[:-1],'own_mw').wind_day_mean.isna().all())
    def test_source_mismatch_fails(self):
        w,p=self.snapshots();p['hourly'][24]['wind_mw']=2100
        with self.assertRaises(ValueError):validate(p,w)

if __name__=='__main__':unittest.main()
