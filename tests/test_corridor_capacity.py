import json,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from corridor_capacity_features import notice_grid,attach,CORRIDORS,DIRECTIONAL,FRACTIONS
from market_outage_features import parse_revision
from capacity_risk_prospective import receipt,validate,VERSION,expected,attach_cap
from forecast_extended import TZ
from swedish_surplus_prospective import decode_exact_weather,FI_WEATHER_COLS,NORDIC_WEATHER_COLS

class CorridorTests(unittest.TestCase):
    def msg(self,mid,version,published,units,active=True):
        return {'messageId':mid,'version':version,'publicationDate':published,'eventStatus':1 if active else 2,'transmissionUnits':units}
    def unit(self,a,b,mw,cap=1000,start='2026-12-29T22:00Z',stop='2026-12-30T00:00Z'):
        return {'inAreaName':a,'outAreaName':b,'installedCapacity':cap,'timePeriods':[{'eventStart':start,'eventStop':stop,'unavailableCapacity':mw}]}
    def test_direction_and_max_not_sum(self):
        r=[self.msg('one',1,'2026-12-29T06:00Z',[self.unit('SE1','FI',400),self.unit('FI','EE',999)]),
           self.msg('two',1,'2026-12-29T07:00Z',[self.unit('SE1','FI',300),self.unit('SE3','FI',200)])]
        x=notice_grid(list(map(parse_revision,r)),[pd.Timestamp('2026-12-29')]);row=x.iloc[0]
        self.assertEqual(row.se1_reported_import_loss_mw,400);self.assertAlmostEqual(row.se1_reported_import_loss_fraction,.4)
        self.assertEqual(row.se3_reported_import_loss_mw,200);self.assertEqual(row.ee_reported_import_loss_mw,0)
        self.assertEqual(x.iloc[2][DIRECTIONAL].sum(),0)
    def test_revision_and_cancellation_no_future(self):
        r=[self.msg('one',1,'2026-12-29T06:00Z',[self.unit('EE','FI',500)]),
           self.msg('one',2,'2026-12-29T07:59Z',[self.unit('EE','FI',600)]),
           self.msg('one',3,'2026-12-29T08:01Z',[],False)]
        x=notice_grid(list(map(parse_revision,r)),[pd.Timestamp('2026-12-29')]);self.assertEqual(x.iloc[0].ee_reported_import_loss_mw,600)
        r[2]['publicationDate']='2026-12-29T08:00Z';x=notice_grid(list(map(parse_revision,r)),[pd.Timestamp('2026-12-29')]);self.assertEqual(x.iloc[0].ee_reported_import_loss_mw,0)
    def test_partial_hour_and_missing_denominator(self):
        r=self.msg('one',1,'2026-12-29T06:00Z',[self.unit('EE','FI',500,0,'2026-12-29T22:15Z','2026-12-29T22:45Z')]);x=notice_grid([parse_revision(r)],[pd.Timestamp('2026-12-29')]);self.assertEqual(x.iloc[0].ee_reported_import_loss_mw,250);self.assertEqual(x.iloc[0].ee_reported_import_loss_fraction,.5)
    def test_aurora_and_constraint_interaction(self):
        d=pd.DataFrame({'origin':pd.to_datetime(['2025-11-12','2025-11-13']),'date':pd.to_datetime(['2025-11-13','2025-11-14']),
          'target':pd.to_datetime(['2025-11-13T04:00Z','2025-11-14T04:00Z']),
          'se_north_surplus_forecast_mw':[5000,5000],'se_south_surplus_forecast_mw':[2000,2000],'ee_surplus_forecast_mw':[-500,500],
          'predicted_net_load_mw':[8000,8000],'market_nuclear_out':[1000,1000]})
        g=d[['origin','target']].copy()
        for k in DIRECTIONAL+FRACTIONS:g[k]=0.
        g['se1_reported_import_loss_fraction']=.5;x=attach(d,g)
        self.assertEqual(x.se1_reference_ceiling_mw.tolist(),[1500,1900]);self.assertEqual(x.se1_import_help_proxy_mw.tolist(),[750,950]);self.assertEqual(x.ee_import_help_proxy_mw.tolist(),[0,500]);self.assertEqual(x.fi_nuclear_import_stress_proxy_mw.tolist(),[7050,6350])
    def test_missing_grid_rejected(self):
        d=pd.DataFrame({'origin':[pd.Timestamp('2025-11-12')],'target':[pd.Timestamp('2025-11-13T04:00Z')]});g=pd.DataFrame(columns=['origin','target',*DIRECTIONAL,*FRACTIONS]).astype({'origin':'datetime64[ns]','target':'datetime64[ns, UTC]'})
        with self.assertRaises((ValueError,TypeError)):attach(d,g)

class ProspectiveCapacityTests(unittest.TestCase):
    def setUp(self):
        self.origin=pd.Timestamp('2026-12-29');self.date=self.origin+pd.Timedelta(days=1)
        grid=expected(self.origin);self.grid=grid[grid.tz_convert(TZ).tz_localize(None).normalize()==self.date]
    def pack(self):
        q=[{'target':str(t+pd.Timedelta(minutes=15*j)),'modified_at':'2026-12-29T06:00Z','min_net_position_mw':-3000,'max_net_position_mw':1000} for t in self.grid for j in range(4)]
        return {'issue':'2026-12-29T08:00Z','retrieved_at':'2026-12-29T07:00Z','target_date':'2026-12-30','hours':len(self.grid),'quarter_rows':q}
    def test_original_capacity_receipt_required(self):
        s=self.pack()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.json';p.write_text(json.dumps(s));h,t,digest=receipt(p,self.origin);self.assertEqual(len(h),24);self.assertEqual(len(digest),64)
            s['retrieved_at']='2026-12-29T08:01Z';p.write_text(json.dumps(s))
            with self.assertRaises(ValueError):receipt(p,self.origin)
            s=self.pack();s['quarter_rows'].pop();p.write_text(json.dumps(s))
            with self.assertRaises(ValueError):receipt(p,self.origin)
    def test_live_snapshot_cutoff(self):
        s={'version':VERSION,'origin':'2026-12-29','generated_at':'2026-12-29T08:50Z','capacity_received':'2026-12-29T07:00Z','weather_received':'2026-12-29T08:10Z','weather_run':'2026-12-28T18:00Z','training_through':'2026-12-26','thresholds':{'control':.3,'capacity':.4},'hourly':[{'target':str(t),'control_risk20':.2,'capacity_risk20':.4} for t in self.grid]}
        validate(s);s['generated_at']='2026-12-29T09:46Z'
        with self.assertRaises(ValueError):validate(s)
        s['generated_at']='2026-12-29T08:50Z';s['hourly'].pop()
        with self.assertRaises(ValueError):validate(s)

    def test_exact_weather_receipt(self):
        grid=expected(self.origin);w=[];n=[]
        for t in grid:
            row={k:1. for k in FI_WEATHER_COLS if k!='target'};row.update(target=str(t),lead=int((t.tz_convert(TZ).tz_localize(None).normalize()-self.origin).days));w.append(row)
            n.append({'target':str(t),**{k:.5 for k in NORDIC_WEATHER_COLS}})
        s={'kind':'exact_00utc_feature_receipt','run':'2026-12-29T00:00Z','fi_features':w,'nordic_features':n}
        f,g=decode_exact_weather(self.origin,s);self.assertEqual(len(f),120);self.assertEqual(len(g),120)
        s['fi_features'][0]['lead']=5
        with self.assertRaises(ValueError):decode_exact_weather(self.origin,s)

if __name__=='__main__':unittest.main()
