import tempfile,unittest,zipfile,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import TZ
from collect_regional_wind_weather import REGIONS,expected,restore_bootstrap
from regional_wind_research import curve,regional_weights,region_features,wind_gate,compare_official,LOAD,CAP

class RegionalWindTests(unittest.TestCase):
    def test_power_curve_and_cutout(self):
        np.testing.assert_allclose(curve([0,2,3,12,22,28,30]),[0,0,0,1,1,0,0]);self.assertGreater(curve([8])[0],0);self.assertLess(curve([25])[0],1)
        with self.assertRaises(ValueError):curve([-1])
    def test_dates_and_dst(self):
        self.assertEqual(len(expected('2026-03-28')),119);self.assertEqual(len(expected('2026-10-24')),121)
    def weights(self,p):
        names=[r[2][0] for r in REGIONS.values()];n=len(names)
        d=pd.DataFrame({'year':[2024]*n+[2025]*n+[2026]*n,'city':names*3,'share':[1]+[0]*(n-1)+[0,1]+[0]*(n-2)+[0,0,1]+[0]*(n-3)})
        d.to_csv(p,index=False)
    def test_previous_year_weights_only_and_ice_proxy(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'weights.csv';self.weights(p)
            w=regional_weights(pd.to_datetime(['2025-12-31','2026-01-01']),p)
            self.assertEqual(w[0,0],1);self.assertEqual(w[0,2],0);self.assertEqual(w[1,1],1)
            date=pd.Timestamp('2026-01-02');loc=date.tz_localize(TZ);times=pd.date_range(loc,loc+pd.DateOffset(days=1),freq='h',inclusive='left').tz_convert('UTC')
            d=pd.DataFrame({'origin':pd.Timestamp('2026-01-01'),'date':date,'target':times})
            for i,r in enumerate(REGIONS):
                d[f'{r}_wind']=np.full(len(d),12. if i==1 else 0.);d[f'{r}_temp']=-2;d[f'{r}_rh']=92
            x=region_features(d,p);self.assertEqual(x.region_power12.iloc[0],1);self.assertEqual(x.region_day_power.iloc[0],1);self.assertEqual(x.region_icing_proxy.iloc[0],1)
            self.assertTrue(np.isnan(x.region_power_ramp.iloc[0]));self.assertEqual(x.region_power_ramp.iloc[1],0)
            z=region_features(d.drop(index=2),p);self.assertTrue(z.region_day_power.isna().all());self.assertTrue(np.isnan(z.loc[3,'region_power_ramp']))
    def test_bootstrap_checksum_and_safe_zip_path(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);b=p/'bootstrap';b.mkdir();z=b/'exact-2026-04.zip'
            with zipfile.ZipFile(z,'w') as f:f.writestr('2026-04-04.csv.gz',b'test bytes')
            def manifest():
                (b/'manifest.json').write_text(json.dumps({'files':{z.name:{'bytes':z.stat().st_size,'sha256':hashlib.sha256(z.read_bytes()).hexdigest()}}}))
            manifest();restore_bootstrap(p/'cache',b);self.assertEqual((p/'cache'/'2026-04-04.csv.gz').read_bytes(),b'test bytes')
            z.write_bytes(b'bad')
            with self.assertRaises(ValueError):restore_bootstrap(p/'cache',b)
            with zipfile.ZipFile(z,'w') as f:f.writestr('../outside.csv.gz',b'unsafe')
            manifest()
            with self.assertRaises(ValueError):restore_bootstrap(p/'cache',b)
    def test_gate_requires_improvement_and_low_wind_safeguard(self):
        b={'overall':{'mae':100,'rmse':120,'low_mae':100},'lead':{'1':{'mae':100}}};good={'overall':{'mae':90,'rmse':110,'low_mae':102},'lead':{'1':{'mae':90}}}
        self.assertTrue(wind_gate(b,good));good['overall']['low_mae']=110;self.assertFalse(wind_gate(b,good))
    def test_snapshot_cutoff_and_complete_hours(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);target=pd.date_range('2026-12-02T00:00Z',periods=4,freq='15min')
            for i,stamp in enumerate(['2026-12-01T07:00Z','2026-12-01T09:00Z']):
                pd.DataFrame({'retrieved_at':stamp,'target':target,'wind_mw':1000+1000*i}).to_csv(p/f'{i}.csv',index=False)
            d=pd.DataFrame({'origin':[pd.Timestamp('2026-12-01')],'target':[target[0]],'date':[pd.Timestamp('2026-12-02')],'lead':[1],'wind_actual':[1100.],'load_actual':[10000.],LOAD:[10000.],CAP:[9000.],'candidate':[1300.]})
            r=compare_official(d,['candidate'],p);self.assertEqual(r['n'],1);self.assertEqual(r['models']['fingrid_mw']['overall']['mae'],100)
            pd.read_csv(p/'0.csv').iloc[:3].to_csv(p/'0.csv',index=False)
            self.assertEqual(compare_official(d,['candidate'],p)['status'],'no_settled_pairs')

if __name__=='__main__':unittest.main()
