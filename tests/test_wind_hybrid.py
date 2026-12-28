import json,tempfile,unittest,zipfile,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from collect_ecmwf_wind import schedule,restore
from collect_regional_wind_weather import expected,REGIONS
from wind_hybrid_model import p95_for,curve,long_weights,daily_actual,short_frame,LOW
from publish_wind_hybrid_shadow import cutoff,envelope,validate_snapshot,evaluate,operator_input

class WindHybridTests(unittest.TestCase):
    def test_p95_no_future_observation(self):
        idx=pd.date_range('2026-01-01T00:00Z','2026-05-01T00:00Z',freq='h');origin=pd.Timestamp('2026-04-01');s=pd.Series(1000.,index=idx)
        x=pd.DataFrame({'origin':[origin]});v=p95_for(x,s).wind_recent_p95.iloc[0];s.loc['2026-04-01':]=20000
        self.assertEqual(p95_for(x,s).wind_recent_p95.iloc[0],v);self.assertEqual(v,1000)
    def test_complete_dst_day(self):
        d=pd.Timestamp('2026-03-29');a=d.tz_localize('Europe/Helsinki');idx=pd.date_range(a,a+pd.DateOffset(days=1),freq='h',inclusive='left').tz_convert('UTC')
        self.assertEqual(len(idx),23);s=pd.Series(2000.,index=idx);self.assertEqual(daily_actual(s).loc[d],2000);self.assertTrue(np.isnan(daily_actual(s.iloc[:-1]).loc[d]))
    def test_power_and_envelope(self):
        np.testing.assert_allclose(curve([0,3,12,28]),[0,0,1,0]);self.assertEqual(envelope(1500,[1000,2000],[-400,800]),[600,2800]);self.assertEqual(envelope(100,[100],[-400,-50]),[0,100])
    def test_cutoff_daylight_saving(self):
        self.assertEqual(cutoff(pd.Timestamp('2026-03-30')),pd.Timestamp('2026-03-29T08:45Z'));self.assertEqual(cutoff(pd.Timestamp('2026-10-26')),pd.Timestamp('2026-10-25T09:45Z'))
    def test_long_weights_choose_on_validation(self):
        rows=[]
        for origin in pd.date_range('2026-01-01',periods=16):
            for lead in range(6,15):rows.append({'origin':origin,'date':origin+pd.Timedelta(days=lead),'lead':lead,'gfs':1000.,'ecmwf':3000.,'actual':2000.})
        w,_=long_weights(pd.DataFrame(rows));self.assertTrue(all(v==.5 for v in w.values()))
    def test_operator_after_08_not_used(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);ts=pd.date_range('2026-12-02T00:00Z',periods=4,freq='15min')
            for time,mw in [('2026-12-01T07:00Z',2000.),('2026-12-01T09:00Z',9000.)]:
                stamp=pd.Timestamp(time);pd.DataFrame({'retrieved_at':stamp,'target':ts,'wind_mw':mw}).to_csv(p/(stamp.strftime('%Y%m%dT%H%M%S%fZ')+'.csv'),index=False)
            result,r=operator_input(pd.Timestamp('2026-12-01'),pd.Timestamp('2026-12-01T10:00Z'),p);self.assertEqual(result.iloc[0],2000);self.assertEqual(r.hour,7)
    def snapshot(self):
        origin=pd.Timestamp('2026-12-01');generated=pd.Timestamp('2026-12-01T13:00Z');h=[];d=[]
        for t in expected(origin):
            date=t.tz_convert('Europe/Helsinki').tz_localize(None).normalize();lead=(date-origin).days
            h.append({'target':t.isoformat(),'date':str(date.date()),'lead':lead,'wind_mw':1000.,'own_mw':1200.,'fingrid_mw':800. if lead<=2 else None,'fingrid_weight':.5 if lead<=2 else 0.,'lower_mw':500.,'upper_mw':1500.,'price_eligible':generated<=cutoff(date)})
        for lead in range(6,15):
            date=origin+pd.Timedelta(days=lead);d.append({'date':str(date.date()),'lead':lead,'wind_mw':1000.,'gfs_mw':1100.,'ecmwf_mw':900.,'fixed_blend_mw':1000.,'lower_mw':500.,'upper_mw':1500.,'fixed_lower_mw':500.,'fixed_upper_mw':1500.,'price_eligible':generated<=cutoff(date)})
        return {'origin':str(origin.date()),'generated_at':generated.isoformat(),'operator_retrieved_at':'2026-12-01T07:00Z','hourly':h,'daily':d}
    def test_immutable_receipt_and_eval_settled_only(self):
        s=self.snapshot();self.assertEqual(validate_snapshot(s),pd.Timestamp(s['generated_at']));self.assertFalse(s['hourly'][0]['price_eligible']);self.assertTrue(s['hourly'][24]['price_eligible'])
        with tempfile.TemporaryDirectory() as td:
            Path(td,'2026-12-01.json').write_text(json.dumps(s));t=pd.Timestamp(s['hourly'][0]['target']);obs=pd.Series([1300.],index=pd.DatetimeIndex([t]));q=evaluate(obs,t+pd.Timedelta(hours=4),td)
            self.assertEqual(q['hourly']['1']['selected']['n'],1);self.assertEqual(q['hourly']['1']['selected']['mae'],300);self.assertEqual(q['hourly']['1']['price_eligible_n'],0);self.assertEqual(q['status'],'collecting')
            r=evaluate(obs,t+pd.Timedelta(hours=2),td);self.assertEqual(r['hourly']['1']['selected']['n'],0)
        s['operator_retrieved_at']='2026-12-01T09:30Z'
        with self.assertRaises(ValueError):validate_snapshot(s)
    def test_ecmwf_schedule_and_checksum(self):
        self.assertEqual([x.weekday() for x in schedule('2026-12-01','2026-12-08')],[2,4,0]);
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);b=p/'boot';b.mkdir();z=b/'ecmwf-2026-12.zip'
            with zipfile.ZipFile(z,'w') as f:f.writestr('2026-12-01.csv.gz',b'archive')
            (b/'manifest.json').write_text(json.dumps({'files':{z.name:{'bytes':z.stat().st_size,'sha256':hashlib.sha256(z.read_bytes()).hexdigest()}}}));restore(p/'cache',b);self.assertEqual((p/'cache'/'2026-12-01.csv.gz').read_bytes(),b'archive')
            z.write_bytes(b'changed')
            with self.assertRaises(ValueError):restore(p/'cache',b)

if __name__=='__main__':unittest.main()
