import unittest
import numpy as np
import pandas as pd
from forecast_extended import VAT,TZ
from net_demand_price_research import NET,SHAPE,add_net_shape,assert_same_pairs,day_bootstrap


def origin_day(origin, date, start=0):
    day=pd.Timestamp(date);local=day.tz_localize(TZ)
    t=pd.date_range(local,local+pd.DateOffset(days=1),freq='h',inclusive='left').tz_convert('UTC')
    return pd.DataFrame({'origin':pd.Timestamp(origin),'date':day,'target':t,'lead':1,NET:np.arange(len(t))+start})


class NetDemandPriceTests(unittest.TestCase):
    def test_dst_days_and_daily_peak(self):
        d=origin_day('2026-03-28','2026-03-29')
        e=origin_day('2026-10-24','2026-10-25')
        self.assertEqual(len(d),23);self.assertEqual(len(e),25)
        z=add_net_shape(pd.concat([d,e],ignore_index=True))
        self.assertEqual(z[SHAPE[0]].iloc[0],11);self.assertEqual(z[SHAPE[1]].iloc[-1],24)
        self.assertEqual(z[SHAPE[2]].iloc[-1],24)
        self.assertTrue(np.isnan(z[SHAPE[4]].iloc[0]));self.assertTrue(np.isnan(z[SHAPE[4]].iloc[23]))
        self.assertEqual(z[SHAPE[4]].iloc[-1],1)
    def test_incomplete_day_and_gap(self):
        d=origin_day('2026-12-01','2026-12-02').drop(index=3)
        z=add_net_shape(d)
        self.assertTrue(z[SHAPE[:4]].isna().all().all())
        self.assertTrue(np.isnan(z.loc[4,SHAPE[4]]));self.assertEqual(z.loc[5,SHAPE[4]],1)
    def test_no_cross_origin_ramps_or_daily_values(self):
        d=pd.concat([origin_day('2026-12-01','2026-12-03'),origin_day('2026-12-02','2026-12-03',10000)],ignore_index=True)
        z=add_net_shape(d)
        self.assertEqual(z.loc[0,SHAPE[0]],11.5);self.assertEqual(z.loc[24,SHAPE[0]],10011.5)
        self.assertTrue(np.isnan(z.loc[24,SHAPE[4]]))
        with self.assertRaises(ValueError):add_net_shape(pd.concat([d,d]))
    def test_pairing_not_only_counts(self):
        d=origin_day('2026-12-01','2026-12-02');assert_same_pairs(d,d.iloc[::-1])
        with self.assertRaises(ValueError):assert_same_pairs(d,d.assign(lead=2))
    def test_day_cluster_delta(self):
        d=pd.concat([origin_day('2026-12-01','2026-12-02'),origin_day('2026-12-02','2026-12-03')],ignore_index=True).assign(actual=10/VAT)
        s=day_bootstrap(d,np.full(len(d),12),np.full(len(d),15),draws=100)
        self.assertAlmostEqual(s['mean_delta'],-3);self.assertAlmostEqual(s['p025'],-3);self.assertEqual(s['fraction_improved'],1)

if __name__=='__main__':unittest.main()
