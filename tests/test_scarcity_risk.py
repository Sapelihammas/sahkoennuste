import tempfile,json,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import VAT
from scarcity_risk_model import RAW,PROB,REF,REF_Q,RISK_FEATURES,SYSTEM_FEATURES,calibration_rows,calibrate,add_risk_features,design,logit
from scarcity_risk_research import budget_threshold
from publish_scarcity_risk_shadow import VERSION,LOAD,validate,evaluate,design as price_design
from collect_regional_wind_weather import expected
from publish_wind_hybrid_shadow import cutoff

class ScarcityRiskTests(unittest.TestCase):
    def test_exact_prior_calibration_only(self):
        dates=pd.date_range('2026-04-01',periods=60)
        d=pd.DataFrame({'date':np.repeat(dates,24),'actual':np.tile(np.r_[np.full(12,1000.),np.full(12,3000.)],60),
                        'exact_run':1,RAW:np.tile(np.r_[np.full(12,.8),np.full(12,.2)],60),'lead':1})
        cut=pd.Timestamp('2026-05-01')
        z=calibration_rows(d,cut);self.assertEqual(z.date.nunique(),30);self.assertTrue((z.date<cut).all())
        q=pd.DataFrame({RAW:[.25,.75],'lead':[1,1]});a,days=calibrate(d,q,cut);self.assertEqual(days,30)
        d.loc[d.date>=cut,'actual']=9999;d.loc[d.date>=cut,RAW]=.99
        b,_=calibrate(d,q,cut);np.testing.assert_allclose(a[PROB],b[PROB])
        d['exact_run']=0;b,days=calibrate(d,q,cut);self.assertEqual(days,0);np.testing.assert_allclose(b[PROB],q[RAW])
    def test_logit_and_forecast_only(self):
        np.testing.assert_allclose(logit([.5]),[0]);self.assertTrue(np.isfinite(logit([0,1])).all())
        with self.assertRaises(ValueError):logit([1.2])
        q=pd.DataFrame({RAW:[.3,.7],'lead':[1,2],'actual':[0,9999]})
        a=design(q,'calibrated');q.actual=8000;np.testing.assert_allclose(a,design(q,'calibrated'))
    def test_daily_probability_and_interactions(self):
        origin=pd.Timestamp('2026-12-01')
        d=pd.DataFrame({'origin':origin,'date':pd.Timestamp('2026-12-02'),'target':expected(origin)[:24],PROB:.5,
                       'net':8000.,'nuclear':1000.,'other':500.,'import':300.,'own_mw':2000.,'wind_q20_raw':1200.,'wind_recent_p95':8000.,LOAD:10000.})
        a=add_risk_features(d,'net',['nuclear','other'],'import');self.assertEqual(a[RISK_FEATURES[1]].iloc[0],.5)
        np.testing.assert_allclose(a[SYSTEM_FEATURES].iloc[0],[4000,750,150])
        self.assertTrue(add_risk_features(d.iloc[:-1])[RISK_FEATURES[1]].isna().all())
        q=d.sample(frac=1,random_state=42);self.assertTrue(price_design(q,True).index.equals(q.index))
    def test_budget_threshold_ties(self):
        p=np.array([.1,.2,.3,.4]);self.assertEqual(int((p>=budget_threshold(p,2)).sum()),2)
        p=np.array([.1,.2,.2,.4]);self.assertLessEqual(int((p>=budget_threshold(p,2)).sum()),2)
    def snapshot(self):
        origin=pd.Timestamp('2026-12-01');gen=pd.Timestamp('2026-12-01T10:00Z');rows=[]
        for t in expected(origin):
            date=t.tz_convert('Europe/Helsinki').tz_localize(None).normalize();rows.append({'target':t.isoformat(),'date':str(date.date()),'lead':(date-origin).days,'price_eligible':gen<=cutoff(date),RAW:.5,PROB:.6,'own_mw':2000.,'wind_q20_raw':1000.,LOAD:10000.,'control_risk20':.2,'scarcity_risk20':.6})
        return {'origin':str(origin.date()),'version':VERSION,'generated_at':gen.isoformat(),'source_generated_at':'2026-12-01T09:00Z','thresholds':{'control':.3,'scarcity':.5},'hourly':rows}
    def test_cutoff_and_settlement(self):
        s=self.snapshot();self.assertEqual(validate(s),pd.Timestamp(s['generated_at']));self.assertFalse(s['hourly'][0]['price_eligible'])
        with tempfile.TemporaryDirectory() as td:
            Path(td,s['origin']+'.json').write_text(json.dumps(s));ix=pd.DatetimeIndex(pd.to_datetime([h['target'] for h in s['hourly']],utc=True))
            w=pd.Series(1500.,index=ix);a=pd.Series(25/VAT,index=ix);q=evaluate(w,a,ix[-1]+pd.Timedelta(hours=4),td)
            self.assertEqual(q['by_lead']['1']['wind'][PROB]['n'],24);self.assertEqual(q['by_lead']['1']['price']['scarcity']['n'],0)
            self.assertEqual(q['by_lead']['2']['price']['scarcity']['true_positive'],24);self.assertEqual(q['by_lead']['2']['price']['control']['true_positive'],0)
        s['hourly'][0]['price_eligible']=True
        with self.assertRaises(ValueError):validate(s)

if __name__=='__main__':unittest.main()
