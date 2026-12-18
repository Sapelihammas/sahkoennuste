import os
from pathlib import Path
import pandas as pd
import requests

now=pd.Timestamp.now(tz="UTC")
rows=[]
for start in pd.date_range("2021-01-01",now.tz_localize(None),freq="YS"):
    end=min(start.tz_localize("UTC")+pd.DateOffset(years=1),now)
    for page in range(1,101):
        r=requests.get("https://data.fingrid.fi/api/datasets/268/data",headers={"x-api-key":os.environ["FINGRID_API_KEY"]},params={"startTime":start.tz_localize("UTC").isoformat(),"endTime":end.isoformat(),"pageSize":1000,"page":page},timeout=60)
        r.raise_for_status()
        data=r.json()["data"]
        rows.extend(data)
        if len(data)<1000: break
    else: raise RuntimeError("Pagination limit reached")
df=pd.DataFrame(rows)
df["timestamp"]=pd.to_datetime(df.startTime,utc=True,format="mixed")
df["capacity_mw"]=pd.to_numeric(df.value,errors="raise")
assert df.capacity_mw.notna().all() and (df.capacity_mw>0).all()
assert df.groupby("timestamp").capacity_mw.nunique().max()==1
df=df[["timestamp","capacity_mw"]].drop_duplicates().sort_values("timestamp")
assert len(df)>10
Path("history").mkdir(exist_ok=True)
df.to_csv("history/wind_capacity.csv",index=False)
print(df.to_string(index=False))
print("Capacity records:",len(df))
