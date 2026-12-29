import unittest
from unittest.mock import patch
import pandas as pd
from collect_jao_preliminary import fi_rows,hour_features,request

class JAOCapacityTests(unittest.TestCase):
    def row(self,t,modified='2026-12-28T07:00:00Z',name='NetPosition_FI',lo=-3500,hi=2000):
        return dict(dateTimeUtc=t,lastModifiedOn=modified,cnecName=name,minFlow=lo,maxFlow=hi)
    def quarter(self,t,modified='2026-12-28T07:00:00Z',lo=-3500,hi=2000):
        return dict(target=t,modified_at=modified,min_net_position_mw=lo,max_net_position_mw=hi)
    def test_network_default_disabled(self):
        with patch.dict("os.environ",{"JAO_AUTOMATED_ACCESS_AUTHORIZED":"0"}):
            with self.assertRaises(PermissionError):request("preliminaryDomain","2026-12-29T00:00Z","2026-12-30T00:00Z")
    def test_exact_fi_not_virtual(self):
        a,b=pd.Timestamp('2026-12-28T22:00Z'),pd.Timestamp('2026-12-29T00:00Z')
        rows=[self.row(str(a)),self.row(str(a),name='NetPosition_FI_FS',lo=-1000),
              self.row(str(a),name='NetPosition_FI_EL',lo=-500)]
        q=fi_rows(dict(data=rows,appliedFilter={'cnecName':'NetPosition_FI'}),a,b)
        self.assertEqual(len(q),1);self.assertEqual(q[0]['min_net_position_mw'],-3500)
        with self.assertRaises(ValueError):fi_rows(dict(data=rows,appliedFilter=None),a,b)
    def test_four_quarters_and_local_lead(self):
        t=pd.date_range('2026-12-28T22:00Z',periods=8,freq='15min')
        q=pd.DataFrame([self.quarter(x,lo=-3500+i*100) for i,x in enumerate(t)])
        h,a=hour_features(q)
        self.assertEqual(len(h),2);self.assertEqual(h.origin.iloc[0],pd.Timestamp('2026-12-28'))
        self.assertEqual(h.date.iloc[0],pd.Timestamp('2026-12-29'))
        self.assertEqual(h.lead.unique().tolist(),[1])
        self.assertEqual(h.fb_import_max_mw.iloc[0],3350)
        self.assertEqual(h.fb_import_min_quarter_mw.iloc[0],3200)
        q.loc[2,'modified_at']='2026-12-28T08:01:00Z'
        h,a=hour_features(q)
        self.assertEqual(len(h),1);self.assertEqual(a['late_quarters'],1)
        self.assertEqual(h.target.iloc[0],t[4])
        self.assertEqual(len(hour_features(q.iloc[:-1])[0]),0)
    def test_duplicate_rejected(self):
        q=pd.DataFrame([self.quarter('2026-12-28T22:00Z')]*2)
        with self.assertRaises(ValueError):hour_features(q)
    def test_dst_fall_day(self):
        a=pd.Timestamp('2026-10-25').tz_localize('Europe/Helsinki').tz_convert('UTC')
        b=pd.Timestamp('2026-10-26').tz_localize('Europe/Helsinki').tz_convert('UTC')
        q=pd.DataFrame([self.quarter(t,modified='2026-10-24T06:00:00Z') for t in pd.date_range(a,b,freq='15min',inclusive='left')])
        h,_=hour_features(q)
        self.assertEqual(len(h),25);self.assertEqual(h.target.nunique(),25)
        self.assertEqual(h.origin.nunique(),1)
    def test_stale_and_future_rows_excluded(self):
        t=pd.date_range('2026-12-28T22:00Z',periods=4,freq='15min')
        q=pd.DataFrame([self.quarter(x,modified='2026-12-24T06:00Z') for x in t])
        h,a=hour_features(q);self.assertEqual(len(h),0);self.assertEqual(a['old_quarters'],4)
    def test_no_import_when_forced_export(self):
        q=pd.DataFrame([self.quarter(x,lo=100) for x in pd.date_range('2026-12-28T22:00Z',periods=4,freq='15min')])
        h,a=hour_features(q);self.assertEqual(h.fb_import_max_mw.iloc[0],0)

if __name__=='__main__':unittest.main()
