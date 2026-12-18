import os
import time
from pathlib import Path
import pandas as pd
import requests
from collect_regional_weather import POINTS, VARIABLES

root = Path("history/regional_partitions")
root.mkdir(parents=True, exist_ok=True)
fields = [f"{v}_previous_day{d}" for d in range(1,6) for v in VARIABLES]
start = pd.Timestamp(os.environ["START_DATE"])
end = pd.Timestamp(os.environ["END_DATE"])
if end < start or (end-start).days > 31:
    raise ValueError("Use batches of at most 32 days")
session = requests.Session()
for first in pd.date_range(start,end,freq="7D"):
    last = min(first+pd.Timedelta(days=6),end)
    expected = ((last-first).days+1)*24
    for name,lat,lon in POINTS:
        path=root/f"{first.date()}_{last.date()}_{name}.csv"
        if path.exists():
            old=pd.read_csv(path)
            if len(old)==expected and set(fields).issubset(old) and not old[fields].isna().any().any() and old.time.nunique()==expected:
                continue
        params=dict(latitude=lat,longitude=lon,hourly=",".join(fields),models="gfs_global",timezone="GMT",wind_speed_unit="ms",start_date=str(first.date()),end_date=str(last.date()))
        for attempt in range(4):
            try:
                r=session.get("https://previous-runs-api.open-meteo.com/v1/forecast",params=params,timeout=(15,60))
                if r.status_code not in (429,500,502,503,504):
                    r.raise_for_status()
                    break
                r.raise_for_status()
            except (requests.Timeout,requests.ConnectionError,requests.HTTPError) as exc:
                if isinstance(exc,requests.HTTPError) and exc.response.status_code not in (429,500,502,503,504): raise
                if attempt==3: raise
                time.sleep(10*2**attempt)
        df=pd.DataFrame(r.json()["hourly"])
        if len(df)!=expected or df.time.nunique()!=expected or df[fields].isna().any().any():
            raise ValueError(f"Incomplete data {name} {first.date()}")
        df["city"]=name
        tmp=path.with_suffix(".tmp")
        df.to_csv(tmp,index=False)
        tmp.replace(path)
        print(f"Saved {path}",flush=True)
        time.sleep(1)
print("Batch complete",flush=True)
