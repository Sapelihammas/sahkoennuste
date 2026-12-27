"""Synthetic tests for receipt-time controls and category revision behavior."""
import tempfile,unittest
from pathlib import Path
import pandas as pd
from collect_nucs_forecast import decode,archive,choose_bounds,FI
from spike_system_context import typed_grid,attach_capacity,GEN
from market_outage_features import parse_revision


def xml(horizon='A31',created='2026-12-27T00:00Z',start='2026-12-28T00:00Z',end='2026-12-29T00:00Z',min_np=-1500,max_np=2200):
    def series(tag,v):
        return f'<TimeSeries><{tag}>{FI}</{tag}><quantity_Measurement_Unit.name>MAW</quantity_Measurement_Unit.name><curveType>A03</curveType><Available_Period><timeInterval><start>{start}</start><end>{end}</end></timeInterval><resolution>PT60M</resolution><Point><position>1</position><quantity>{v}</quantity></Point></Available_Period></TimeSeries>'
    return (f'<Unavailability_MarketDocument xmlns="urn:test"><mRID>synthetic</mRID><revisionNumber>1</revisionNumber><type>A78</type><process.processType>{horizon}</process.processType><createdDateTime>{created}</createdDateTime><docStatus><value>A36</value></docStatus>'+series('in_Domain.mRID',min_np)+series('out_Domain.mRID',max_np)+'</Unavailability_MarketDocument>').encode()


def revision(version,when,status=1):
    return parse_revision({'messageId':'synthetic','version':version,'publicationDate':when,'eventStatus':status,
      'productionUnits':[{'areaEic':FI,'eic':'synthetic','fuelType':14,'installedCapacity':1000,'timePeriods':[{'eventStart':'2026-12-28T00:00Z','eventStop':'2026-12-30T00:00Z','unavailableCapacity':500}]}]})

class SystemContextTests(unittest.TestCase):
    def test_receipt_not_created_time_priority(self):
        with tempfile.TemporaryDirectory() as d:
            archive(xml('A32',min_np=-3000), 'month',d,'2026-12-27T06:00Z')
            archive(xml('A31',min_np=-1200),'week',d,'2026-12-27T09:00Z')
            a=choose_bounds(d,'2026-12-27T08:00Z','2026-12-28T10:00Z')
            b=choose_bounds(d,'2026-12-27T10:00Z','2026-12-28T10:00Z')
            self.assertEqual(a['min_np_mw'],-3000);self.assertEqual(b['min_np_mw'],-1200)
            self.assertIsNone(choose_bounds(d,'2026-12-27T05:00Z','2026-12-28T10:00Z'))
    def test_reject_future_creation_and_wrong_horizon(self):
        with self.assertRaises(ValueError):decode(xml(),'week','2026-12-26T23:00Z')
        with self.assertRaises(ValueError):decode(xml(),'month','2026-12-27T08:00Z')
    def test_no_imputation_at_end(self):
        with tempfile.TemporaryDirectory() as d:
            archive(xml(),'week',d,'2026-12-27T06:00Z')
            self.assertIsNone(choose_bounds(d,'2026-12-27T08:00Z','2026-12-29T00:00Z'))
    def test_type_changes_and_cancellation(self):
        a=revision(1,'2026-12-27T06:00Z');b=revision(2,'2026-12-27T09:00Z');c=revision(3,'2026-12-28T09:00Z',3)
        types={('synthetic',1):'type2',('synthetic',2):'type1',('synthetic',3):'type1'}
        d=typed_grid([a,b,c],types,{'synthetic':a.published},['2026-12-27','2026-12-28','2026-12-29'],[GEN[0]])
        group=d.groupby('origin')[[GEN[0]+'_type1',GEN[0]+'_type2',GEN[0]+'_recent_notice']].max()
        self.assertEqual(group.loc['2026-12-27'].tolist(),[0,500,500]);self.assertEqual(group.loc['2026-12-28'].tolist(),[500,0,0]);self.assertEqual(group.loc['2026-12-29'].tolist(),[0,0,0])
    def test_capacity_lag(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cap.csv';pd.DataFrame({'timestamp':['2026-11-25T00:00Z','2026-12-01T00:00Z'],'capacity_mw':[9000,9500]}).to_csv(p,index=False)
            f=pd.DataFrame({'origin':[pd.Timestamp('2026-12-27')],'wind_proxy':[.4],'day_wind_proxy':[.5]})
            o,_=attach_capacity(f,p);self.assertEqual(o.iloc[0].capacity_lag30_mw,9000);self.assertEqual(o.iloc[0].wind_capacity_scaled_proxy,3600)

if __name__=='__main__':unittest.main()
