"""Synthetic fixture tests; source data are never embedded."""
import tempfile,unittest,json
from pathlib import Path
import numpy as np
import pandas as pd
from nordic_market_features import nve_weekly,HYDRO
from market_outage_features import parse_revision,features_by_origin,GEN
from collect_nordic_weather import aggregate,POINTS

class NordicTests(unittest.TestCase):
    def test_hydro_release_delay_and_climatology(self):
        rows=[]
        for date,fill,next_date in [("2020-01-05",.5,"0001-01-01T00:00:00"),
                                    ("2026-01-04",.7,"2026-01-18T13:00:00"),
                                    ("2026-01-11",.8,"2026-01-21T13:00:00")]:
            for typ,no in [("NO",0),("EL",3),("EL",4)]:
                rows.append(dict(dato_Id=date,omrType=typ,omrnr=no,
                    fyllingsgrad=fill,fylling_TWh=fill*10,kapasitet_TWh=10,
                    neste_Publiseringsdato=next_date))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"test.json";p.write_text(json.dumps(rows));d=nve_weekly(p)
        first=d[d.date==pd.Timestamp("2026-01-04")].iloc[0]
        self.assertEqual(first.known_at,pd.Timestamp("2026-01-11"))
        self.assertAlmostEqual(first[HYDRO[0]],.2)
        last=d[d.date==pd.Timestamp("2026-01-11")].iloc[0]
        self.assertEqual(last.known_at,pd.Timestamp("2026-01-19"))
    def test_swedish_nuclear_filter(self):
        def unit(area,fuel,eic):
            return {"areaName":area,"eic":eic,"fuelType":fuel,"installedCapacity":1000,
              "timePeriods":[{"eventStart":"2026-01-02T00:00:00Z","eventStop":"2026-01-03T00:00:00Z","unavailableCapacity":500}]}
        r=parse_revision({"eventStatus":1,"messageId":"test","version":1,"publicationDate":"2026-01-01T07:00:00Z",
                           "productionUnits":[unit("SE3",14,"a"),unit("FI",14,"b"),unit("SE3",19,"c")]},
                           production_areas=("SE3",),include_border=False,only_fuel=14)
        f=features_by_origin([r],["2026-01-01"])
        self.assertEqual(f[GEN[0]].max(),500)
        self.assertEqual(f[GEN[1]].max(),0)
    def test_weather_proxy_units(self):
        times=pd.date_range("2026-01-01",periods=2,freq="h",tz="UTC")
        x=[{"hourly_units":{"wind_speed_100m":"m/s"},"hourly":{"time":[t.isoformat() for t in times],
                 "temperature_2m":[7,17],"wind_speed_100m":[3,12]}} for _ in POINTS]
        d=aggregate(x,times)
        self.assertAlmostEqual(d.nordic_heating.iloc[0],10)
        self.assertAlmostEqual(d.nordic_heating.iloc[1],0)
        self.assertAlmostEqual(d.dk_wind.iloc[0],0)
        self.assertAlmostEqual(d.dk_wind.iloc[1],1)

if __name__=="__main__":unittest.main()
