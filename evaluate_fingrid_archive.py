from pathlib import Path
import pandas as pd
import numpy as np
files=sorted(Path("wind_archive").rglob("*.csv"))
assert files, "No Fingrid snapshots available"
f=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
for c in ["retrieved_at","target"]:
    f[c]=pd.to_datetime(f[c],utc=True,format="mixed")
f=f.drop_duplicates(["retrieved_at","target"])
assert (f.target>=f.retrieved_at).all()
f["hour"]=f.target.dt.floor("h")
# One complete hourly forecast per retrieval; no mixing forecast vintages.
h=f.groupby(["retrieved_at","hour"]).wind_mw.agg(["mean","count"]).reset_index()
h=h[h["count"]==4].copy()
h["lead_hours"]=(h.hour-h.retrieved_at).dt.total_seconds()/3600
h=h[h.lead_hours>=0]
h["lead_day"]=(h.lead_hours//24+1).astype(int)
h=h[h.lead_day<=3]
# Select earliest available retrieval in each lead band, independently of actuals.
h=h.sort_values("retrieved_at").drop_duplicates(["hour","lead_day"])
g=pd.read_csv("history/fingrid.csv")
g["timestamp"]=pd.to_datetime(g.timestamp,utc=True,format="mixed")
y=g.drop_duplicates("timestamp").set_index("timestamp").wind.sort_index().resample("1h").mean()
h["actual_mw"]=h.hour.map(y)
h["error"]=h["mean"]-h.actual_mw
print("Snapshots",len(files),"Hourly forecasts",len(h),"Matched actuals",h.actual_mw.notna().sum())
for d,x in h.groupby("lead_day"):
    e=x.error.dropna()
    print("Lead day",d,"forecasts",len(x),"matched",len(e),"MAE",e.abs().mean(),"bias",e.mean())
h.to_csv("fingrid_archive_evaluation.csv",index=False)
print("No blend weights fitted: requires contemporaneous H forecasts and independent validation.")
