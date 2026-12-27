"""Synthetic publication histories only. No protected raw messages."""
import unittest
import pandas as pd
from market_outage_features import parse_revision,features_by_origin,GEN,BORDER

FI="10YFI-1--------U"
def period(start="2026-02-02T00:00:00Z",stop="2026-02-03T00:00:00Z",mw=500):
    return {"eventStart":start,"eventStop":stop,"unavailableCapacity":mw}
def plant(eic="synthetic-parent",mw=500):
    return {"areaEic":FI,"areaName":"FI","eic":eic,"fuelType":14,
            "installedCapacity":1000,"timePeriods":[period(mw=mw)]}
def revision(thread,version,publication="2026-02-01T07:00:00Z",status=1,**kwargs):
    return parse_revision({"messageId":thread,"version":version,"publicationDate":publication,
                           "eventStatus":status,"isOutdated":True,**kwargs})
def at(df,target,origin="2026-02-01"):
    return df[(df.origin==pd.Timestamp(origin))&(df.target==pd.Timestamp(target))].iloc[0]

class MarketFeatureTests(unittest.TestCase):
    def test_revision_and_cancellation(self):
        original=plant();original["timePeriods"]=[period(stop="2026-02-05T00:00:00Z")]
        changed=plant(mw=200);changed["timePeriods"]=[period(stop="2026-02-05T00:00:00Z",mw=200)]
        a=revision("A",1,productionUnits=[original])
        future=revision("A",2,"2026-02-01T09:00:00Z",productionUnits=[changed])
        cancel=revision("A",3,"2026-02-02T09:00:00Z",status=3)
        df=features_by_origin([a,future,cancel],["2026-02-01","2026-02-02","2026-02-03"])
        self.assertEqual(at(df,"2026-02-02T12:00Z")[GEN[0]],500)
        self.assertEqual(at(df,"2026-02-02T22:00Z","2026-02-02")[GEN[0]],200)
        self.assertEqual(float(df[df.origin==pd.Timestamp("2026-02-03")][GEN[0]].max()),0)
    def test_duplicate_parent_and_children(self):
        p=plant(mw=500)
        child={"areaEic":FI,"eic":"synthetic-child","productionUnitEic":p["eic"],
               "productionUnitInstalledCapacity":1000,"installedCapacity":500,
               "fuelType":14,"timePeriods":[period(mw=400)]}
        child2=dict(child,eic="synthetic-child2")
        df=features_by_origin([revision("a",1,productionUnits=[p]),revision("b",1,productionUnits=[p]),
              revision("c",1,generationUnits=[child]),revision("d",1,generationUnits=[child2])],["2026-02-01"])
        self.assertEqual(at(df,"2026-02-02T12:00Z")[GEN[0]],800)
    def test_directions_and_partial_hour(self):
        imp={"inAreaName":"SE1","outAreaName":"FI","installedCapacity":1200,
             "timePeriods":[period("2026-02-02T12:30Z","2026-02-02T13:00Z",600)]}
        exp=dict(imp,inAreaName="FI",outAreaName="SE1")
        foreign=dict(imp,inAreaName="SE1",outAreaName="SE2")
        d=features_by_origin([revision("a",1,transmissionUnits=[imp,exp,foreign]),revision("b",1,transmissionUnits=[imp])],["2026-02-01"])
        row=at(d,"2026-02-02T12:00Z")
        self.assertEqual(row[BORDER[0]],300);self.assertEqual(row[BORDER[1]],300)
    def test_dst(self):
        d=features_by_origin([],["2026-03-28","2026-10-24"])
        counts=d.groupby(["origin","date"]).size()
        self.assertEqual(counts.loc[(pd.Timestamp("2026-03-28"),pd.Timestamp("2026-03-29"))],23)
        self.assertEqual(counts.loc[(pd.Timestamp("2026-10-24"),pd.Timestamp("2026-10-25"))],25)

if __name__=="__main__":unittest.main()
