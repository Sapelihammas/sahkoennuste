"""Archive one raw V2 forecast per Finnish day and score realized market prices.
The original forecast is immutable, before publication of its target prices.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

TZ="Europe/Helsinki"
VAT=1.255
ARCHIVE=Path("evaluation/live_v2")
OUTPUT=Path("docs/forecast-v2-evaluation.json")


def eligible(origin,target):
    # Conservative noon cutoff on the preceding local calendar day.
    local=target.tz_convert(TZ)
    cutoff=local.normalize()-pd.DateOffset(days=1)+pd.Timedelta(hours=12)
    return origin<cutoff


def main():
    current=json.loads(Path("docs/forecast-v2.json").read_text())
    origin=pd.Timestamp(current["updated"]).tz_convert("UTC")
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    file=ARCHIVE/(str(origin.tz_convert(TZ).date())+".json")
    if not file.exists():
        file.write_text(json.dumps(current,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    actual=pd.read_csv("history/prices.csv")
    actual["timestamp"]=pd.to_datetime(actual["startTime"],utc=True,format="mixed")
    s=actual.drop_duplicates("timestamp").set_index("timestamp")["price_excl_vat"].astype(float).sort_index()
    h=s.resample("1h").agg(["mean","count"])
    actual=h["mean"].where(h["count"]==4).dropna()*VAT
    now=pd.Timestamp.now(tz="UTC")
    matched=[]
    for path in sorted(ARCHIVE.glob("*.json")):
        d=json.loads(path.read_text())
        issued=pd.Timestamp(d["updated"]).tz_convert("UTC")
        for r in d["forecast_hourly"]:
            t=pd.Timestamp(r["start"]).tz_convert("UTC")
            if t<now-pd.Timedelta(days=90) or t+pd.Timedelta(hours=1)>now or t not in actual.index:
                continue
            if issued>=t or not eligible(issued,t):continue
            lead=(t.tz_convert(TZ).date()-issued.tz_convert(TZ).date()).days
            if not 1<=lead<=5:continue
            matched.append({"target":t,"origin":issued,"day":lead,"error":float(r["price"])-float(actual.loc[t])})
    df=pd.DataFrame(matched)
    out={"updated":now.isoformat(),"model":"price_v2_experimental","unit":"snt/kWh",
         "snapshot_count":len(list(ARCHIVE.glob("*.json"))),"evaluated_hours":len(df),
         "target_days":0,"by_day":[],"window_days":90,
         "note":"One forecast per issue date; target prices not published at issue; repeated target hours across horizons are distinct predictions."}
    if not df.empty:
        out["target_days"]=int(df.target.dt.tz_convert(TZ).dt.date.nunique())
        for day,g in df.groupby("day"):
            e=g.error.to_numpy()
            out["by_day"].append({"day":int(day),"n":len(e),
                "mae":round(float(np.abs(e).mean()),3),"bias":round(float(e.mean()),3),
                "rmse":round(float(np.sqrt(np.mean(e**2))),3)})
    tmp=OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(OUTPUT)
    print("Archived",out["snapshot_count"],"daily vintages; evaluated",out["evaluated_hours"],"hourly outcomes")

if __name__=="__main__":
    main()
