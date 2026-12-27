"""Synthetic timing, matching and risk checks for weather-only shadow."""
import unittest
import pandas as pd
import numpy as np
from forecast_extended import TZ
from publish_spike_price_shadow import assemble,settled,summarize

CONFIG={'version':'test','rule':{'method':'tail','cutoff':.2,'strength':1.},'risk20_cutoff':.15,'risk50_cutoff':.5}

def fixture(origin='2026-03-28'):
    d=pd.Timestamp(origin);hours=pd.date_range(d.tz_localize(TZ)+pd.DateOffset(days=1),d.tz_localize(TZ)+pd.DateOffset(days=6),freq='h',inclusive='left').tz_convert('UTC')
    now=d.tz_localize(TZ).tz_convert('UTC')+pd.Timedelta(hours=9)
    rows=[{'start':x.isoformat(),'end':(x+pd.Timedelta(hours=1)).isoformat(),'lead':(x.tz_convert(TZ).date()-d.date()).days,'price':5.,'prepublication':True} for x in hours]
    base={'status':'shadow_only','origin':origin,'updated':(now-pd.Timedelta(hours=1)).isoformat(),'nordic_updated':(now-pd.Timedelta(hours=2)).isoformat(),'v2_updated':(now-pd.Timedelta(hours=3)).isoformat(),'hourly':rows}
    pred=pd.DataFrame({'origin':d,'target':hours,'risk20':.4,'risk50':.05,'tail':30.,'weighted':20.})
    return base,pred,now

class ShadowTests(unittest.TestCase):
    def test_dst_complete_grid_and_no_prod(self):
        base,pred,now=fixture();out=assemble(base,pred,CONFIG,now)
        self.assertEqual(len(out['hourly']),119);self.assertEqual(out['status'],'shadow_only');self.assertEqual(out['hourly'][0]['corrected_price'],15)
        self.assertNotIn('alert',out['hourly'][0]);self.assertTrue(all(x['prepublication'] for x in out['hourly']))
    def test_reject_incomplete_and_future(self):
        b,p,now=fixture()
        with self.assertRaises(ValueError):assemble(b,p.iloc[:-1],CONFIG,now)
        with self.assertRaises(ValueError):assemble(b,p,CONFIG,now-pd.Timedelta(hours=2))
    def test_late_price_or_unsettled_excluded(self):
        b,p,now=fixture();late=now+pd.Timedelta(hours=10);out=assemble(b,p,CONFIG,late)
        actual=pd.Series(10.,index=pd.DatetimeIndex(p.target))
        rows=settled(out,actual,late+pd.Timedelta(days=2),CONFIG)
        self.assertTrue(all(x['lead']>1 for x in rows)); self.assertTrue(all(x['date']<str((late+pd.Timedelta(days=2)).tz_convert(TZ).date()) for x in rows))
    def test_insufficient_events_never_review(self):
        b,p,now=fixture();out=assemble(b,p,CONFIG,now);actual=pd.Series(1.,index=pd.DatetimeIndex(p.target));rows=settled(out,actual,now+pd.Timedelta(days=7),CONFIG)
        self.assertEqual(summarize(pd.DataFrame(rows),CONFIG)['status'],'collecting')

if __name__=='__main__':unittest.main()
