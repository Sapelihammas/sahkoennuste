import tempfile,unittest,zipfile
from pathlib import Path
import pandas as pd
from collect_nordic_weather import FEATURES,seed_cache
from train_nordic_weather_shadow import attach

class NordicShadowTests(unittest.TestCase):
    def fixtures(self):
        # Spring DST day in Finland has 23 hours, not 24.
        d=pd.Timestamp("2026-03-29");origin=pd.Timestamp("2026-03-28")
        local=d.tz_localize("Europe/Helsinki")
        t=pd.date_range(local,local+pd.DateOffset(days=1),freq="h",inclusive="left").tz_convert("UTC")
        w=pd.DataFrame({"origin":origin,"target":t,"exact_run":1})
        n=w.assign(**{k:.5 for k in FEATURES})
        s=w.assign(date=d);l=pd.DataFrame({"origin":[origin],"date":[d]})
        return s,l,w,n

    def test_calendar_and_matching(self):
        s,l,w,n=self.fixtures()
        ss,ll,audit=attach(s,l,w,n)
        self.assertEqual(len(ss),23);self.assertEqual(len(ll),1)
        self.assertEqual(ll["day_dk_wind"].iloc[0],.5)
        self.assertEqual(audit["exact_origins"],1)

    def test_reject_incomplete_or_wrong_vintage(self):
        s,l,w,n=self.fixtures()
        with self.assertRaises(ValueError):attach(s,l,w,n.iloc[:-1])
        with self.assertRaises(ValueError):attach(s,l,w,n.assign(exact_run=0))

    def test_bootstrap_refuses_traversal(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);b=p/"boot";b.mkdir()
            with zipfile.ZipFile(b/"bad.zip","w") as z:z.writestr("../bad.csv.gz","x")
            with self.assertRaises(ValueError):seed_cache(p/"cache",b)

if __name__=="__main__":unittest.main()
