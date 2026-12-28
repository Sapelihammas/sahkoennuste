import json,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import VAT
from collect_regional_wind_weather import expected
from publish_wind_hybrid_shadow import cutoff
from low_wind_model import WEIGHTS,LOWER,lower_bound,weights,select,quantile_score,downside
from low_wind_gate import gate,GRID
from publish_low_wind_shadow import validate,evaluation,price_features
from low_wind_specialist_research import specialist_features,SPECIAL

class LowWindTests(unittest.TestCase):
    def test_reweight_targets_only_during_training(self):
        d=pd.DataFrame({'origin':pd.to_datetime(['2026-01-01']*3),'actual':[100.,2000.,2001.],'exact_run':[1,1,1]})
        np.testing.assert_allclose(weights(d,1.5),[1.5,1.5,1.])
        np.testing.assert_allclose(weights(d,3),[3,3,1])
    def test_order_and_quantile_metric(self):
        np.testing.assert_allclose(lower_bound([-10,1500,2500],[1000,1200,3000]),[0,1200,2500])
        d=pd.DataFrame({'actual':[0.,100.,200.,300.,400.],'date':pd.Timestamp('2026-12-01')})
        a=quantile_score(d,[50.,50.,50.,50.,50.]);self.assertEqual(a['below_fraction'],.2)
        with self.assertRaises(ValueError):lower_bound([np.nan],[1000])
    def test_validation_selection(self):
        d=pd.DataFrame({'actual':[1000.,1500.,5000.,6000.],'origin':pd.Timestamp('2026-12-01'),'date':pd.Timestamp('2026-12-02'),
            'own_mw':[1600.,2000.,5100.,5900.],'low_weight_1p5':[1300.,1700.,5100.,5900.],'low_weight_3':[900.,1400.,3000.,4000.]})
        selected,_=select(d);self.assertEqual(selected,'low_weight_1p5')
    def test_gate_does_not_use_realized_wind(self):
        d=pd.DataFrame({'own_mw':[1000.,6000.],'low_weight_1p5':[500.,3500.],'actual':[500.,500.]})
        r=next(r for r in GRID if r['signal']=='own_mw' and r['specialist']=='low_weight_1p5')
        a=gate(d,r);d['actual']=9000.;np.testing.assert_equal(gate(d,r),a);np.testing.assert_allclose(a,[500,6000])
    def test_daily_peak_only_complete_forecast(self):
        origin=pd.Timestamp('2026-12-01');t=expected(origin)[:24]
        d=pd.DataFrame({'origin':origin,'date':pd.Timestamp('2026-12-02'),'target':t,'own_mw':2000.,LOWER:1200.,'load':10000.,'wind_recent_p95':8000.,'special':800.})
        a=downside(d,'own_mw','load');self.assertEqual(a.net_low_day_peak_mw.iloc[0],8800)
        self.assertTrue(downside(d.iloc[:-1],'own_mw','load').net_low_day_peak_mw.isna().all())
        s=specialist_features(d,'special','own_mw','load');self.assertEqual(s[SPECIAL[-1]].iloc[0],9200)
        q=price_features(d,'own_mw',True);self.assertEqual(q.wind_q20_day_min_mw.iloc[0],1200)
    def snapshot(self):
        origin=pd.Timestamp('2026-12-01');gen=pd.Timestamp('2026-12-01T10:00Z')
        rows=[]
        for t in expected(origin):
            date=t.tz_convert('Europe/Helsinki').tz_localize(None).normalize();lead=(date-origin).days
            row={'target':t.isoformat(),'date':str(date.date()),'lead':lead,'price_eligible':gen<=cutoff(date),'own_mw':2200.,'low_weight_1p5':1600.,'low_weight_3':1000.,LOWER:700.,'wind_q20_mw':700.}
            for k,v in [('own',10.),('scarce',17.),('scarce_q20',23.)]:row.update({k+'_price':v,k+'_risk20':.4})
            rows.append(row)
        return {'origin':str(origin.date()),'generated_at':gen.isoformat(),'wind_source_generated_at':'2026-12-01T09:00Z','selected':'low_weight_1p5','hourly':rows}
    def test_snapshot_cutoff_and_quantile(self):
        s=self.snapshot();self.assertEqual(validate(s),pd.Timestamp(s['generated_at']));self.assertFalse(s['hourly'][0]['price_eligible'])
        s['hourly'][0]['price_eligible']=True
        with self.assertRaises(ValueError):validate(s)
        s=self.snapshot();s['hourly'][0]['wind_q20_mw']=1800
        with self.assertRaises(ValueError):validate(s)
    def test_eval_prepublication_price_only(self):
        s=self.snapshot()
        with tempfile.TemporaryDirectory() as td:
            Path(td,s['origin']+'.json').write_text(json.dumps(s));idx=pd.DatetimeIndex(pd.to_datetime([h['target'] for h in s['hourly']],utc=True))
            w=pd.Series(1300.,index=idx);a=pd.Series(25/VAT,index=idx);r=evaluation(w,a,idx[-1]+pd.Timedelta(hours=4),td)
            self.assertEqual(r['by_lead']['1']['wind']['own_mw']['n'],24);self.assertEqual(r['by_lead']['1']['price']['own']['n'],0)
            self.assertAlmostEqual(r['by_lead']['2']['price']['scarce_q20']['spike_mae'],2)
            self.assertEqual(r['status'],'collecting')

if __name__=='__main__':unittest.main()
