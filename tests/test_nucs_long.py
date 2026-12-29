"""Synthetic only: never download NUCS or use private source data in CI."""
import io,json,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from collect_nucs_forecast import decode,archive,Receipts,choose_bounds,query_params,fetch,FI
from nucs_long_shadow import period_capacity,hours,review,validate,VERSION


def xml(process='A31',start='2027-01-03T22:00Z',end='2027-01-04T22:00Z',lower=-2000,upper=1500,lower_points=None,upper_points=None,reason=None,docid='x',revision=1,status='A36',created='2026-12-29T08:00Z',omit_export=False):
    def series(tag,v,points):
        data=points or [(1,v)]
        p=''.join(f'<Point><position>{i}</position><quantity>{q}</quantity></Point>' for i,q in data)
        r=f'<Reason><code>{reason}</code></Reason>' if reason else ''
        return f'<TimeSeries><{tag}>{FI}</{tag}><quantity_Measurement_Unit.name>MAW</quantity_Measurement_Unit.name><curveType>A03</curveType><Available_Period><timeInterval><start>{start}</start><end>{end}</end></timeInterval><resolution>PT15M</resolution>{p}</Available_Period>{r}</TimeSeries>'
    body=series('in_Domain.mRID',lower,lower_points)+(series('out_Domain.mRID',upper,upper_points) if not omit_export else '') if status!='A09' else ''
    return f'<Unavailability_MarketDocument xmlns="urn:test"><mRID>{docid}</mRID><revisionNumber>{revision}</revisionNumber><type>A78</type><process.processType>{process}</process.processType><createdDateTime>{created}</createdDateTime><docStatus><value>{status}</value></docStatus>{body}</Unavailability_MarketDocument>'.encode()


def zips(*files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        for i,x in enumerate(files):z.writestr(f'{i}.xml',x)
    return b.getvalue()

class NucsLongTests(unittest.TestCase):
    def setUp(self):
        self.start='2027-01-03T22:00Z';self.end='2027-01-04T22:00Z';self.cut='2026-12-29T12:00Z';self.seen='2026-12-29T10:00Z'
    def test_signed_blocks_weighted_subhour(self):
        with tempfile.TemporaryDirectory() as d:
            archive(xml(lower_points=[(1,-1800),(3,200)],upper=2500),'week',d,self.seen,start=self.start,end=self.end)
            b=choose_bounds(d,self.cut,self.start)
            self.assertAlmostEqual(b['min_np_mw'],-800);self.assertAlmostEqual(b['import_mean_mw'],900);self.assertEqual(b['import_min_mw'],0);self.assertAlmostEqual(b['forced_export_fraction'],.5)
    def test_month_fallback_and_week_failure(self):
        with tempfile.TemporaryDirectory() as d:
            archive(xml('A32',lower=-2100),'month',d,self.seen,start=self.start,end=self.end)
            archive(xml(reason='B27'),'week',d,'2026-12-29T11:00Z',start=self.start,end=self.end)
            self.assertEqual(choose_bounds(d,'2026-12-29T10:30Z',self.start)['min_np_mw'],-2100)
            self.assertIsNone(choose_bounds(d,self.cut,self.start))
    def test_missing_direction_and_cancelled_scope_prevent_stale(self):
        with tempfile.TemporaryDirectory() as d:
            archive(xml(),'week',d,self.seen,start=self.start,end=self.end)
            archive(xml(omit_export=True),'week',d,'2026-12-29T10:30Z',start=self.start,end=self.end)
            self.assertIsNone(choose_bounds(d,self.cut,self.start))
            archive(xml(status='A09',revision=2),'week',d,'2026-12-29T11:00Z',start=self.start,end=self.end)
            self.assertIsNone(choose_bounds(d,self.cut,self.start))
    def test_zip_revision_and_other_document(self):
        unrelated=b'<Capacity_MarketDocument><type>B31</type></Capacity_MarketDocument>'
        raw=zips(xml(),xml(revision=2,lower=-1800),unrelated)
        f=decode(raw,'week',self.seen);self.assertEqual(f.loc[f.direction=='min_np_mw','mw'].tolist(),[-1800])
    def test_scope_gap_does_not_use_stale_month(self):
        with tempfile.TemporaryDirectory() as d:
            archive(xml('A32'),'month',d,self.seen,start=self.start,end=self.end)
            archive(xml(end='2027-01-04T00:00Z'),'week',d,'2026-12-29T11:00Z',start=self.start,end=self.end)
            s=period_capacity(Receipts(d),self.cut,'2027-01-04','2027-01-05');self.assertEqual(s['hours_known'],2);self.assertIsNone(s['features'])
    def test_reference_status_and_complete_day(self):
        with tempfile.TemporaryDirectory() as d:
            archive(xml(reason='B84'),'week',d,self.seen,start=self.start,end=self.end)
            Path(d,'shadow_review.json').write_text('{}') # not a receipt
            s=period_capacity(Receipts(d),self.cut,'2027-01-04','2027-01-05');self.assertEqual(s['hours_known'],24);self.assertEqual(s['features']['reference_fraction'],1);self.assertEqual(s['features']['week_fraction'],1)
    def test_finnish_dst(self):
        self.assertEqual(len(hours('2027-03-28','2027-03-29')),23);self.assertEqual(len(hours('2027-10-31','2027-11-01')),25)
    def test_inconsistent_bounds_and_archive_hash(self):
        with tempfile.TemporaryDirectory() as d:
            m=archive(xml(lower=200,upper=100),'week',d,self.seen,start=self.start,end=self.end)
            self.assertIsNone(choose_bounds(d,self.cut,self.start))
            Path(d,m['raw']).write_bytes(xml())
            with self.assertRaises(ValueError):choose_bounds(d,self.cut,self.start)
    def test_documented_api_variants_and_access_gate(self):
        self.assertEqual(query_params('week',self.start,self.end)['fbForecast'],'A31')
        self.assertEqual(query_params('month',self.start,self.end,'portal')['processType'],'A32')
        with patch.dict('os.environ',{'NUCS_API_TOKEN':'synthetic','NUCS_API_ACCESS_CONFIRMED':'0'}):
            with self.assertRaises(PermissionError):fetch('week',self.start,self.end)
    def test_receipt_not_backdated_and_full_scope_required(self):
        with tempfile.TemporaryDirectory() as d:
            # Runtime capture without explicit scope is rejected.
            with patch('collect_nucs_forecast.datetime') as clock:
                clock.now.return_value=pd.Timestamp(self.seen).to_pydatetime()
                with self.assertRaises(ValueError):archive(xml(),'week',d)
    def test_prospective_baseline_no_capacity_no_candidate(self):
        origin=pd.Timestamp('2026-12-29');s={'version':VERSION,'origin':str(origin.date()),'cutoff':self.cut,'generated_at':'2026-12-29T12:01Z','price_data_through':'2026-12-28','days':[],'months':[]}
        with tempfile.TemporaryDirectory() as d:
            for i in range(6,15):
                a=origin+pd.Timedelta(days=i);b=a+pd.Timedelta(days=1)
                s['days'].append({'date':str(a.date()),'price':8.,'lower':2.,'upper':18.,'nucs':period_capacity(Receipts(d),self.cut,a,b)})
            for i in range(1,7):
                a=origin.replace(day=1)+pd.DateOffset(months=i);b=a+pd.DateOffset(months=1)
                s['months'].append({'month':a.strftime('%Y-%m'),'price':8.,'lower':2.,'upper':18.,'nucs':period_capacity(Receipts(d),self.cut,a,b)})
            validate(s);Path(d,'2026-12-29.json').write_text(json.dumps(s))
            actual=pd.Series(5.,index=pd.date_range('2027-01-01','2027-02-01',freq='D'))
            r=review(actual,'2027-02-02T00:00Z',d);self.assertEqual(r['periods']['days']['settled_baseline_pairs'],9);self.assertEqual(r['periods']['days']['settled_capacity_pairs'],0);self.assertIsNone(r['periods']['months']['matched_baseline_mae']);self.assertFalse(r['periods']['days']['training_review_ready'])
            s['days'][0]['nucs']['receipts']=[['week','hash','2026-12-29T12:02Z']]
            with self.assertRaises(ValueError):validate(s)

if __name__=='__main__':unittest.main()
