"""Archive one immutable challenger per Finnish issue day, evaluate settled prices.
Never use a published/known target as an independent prospective forecast.
Matching is by issue date, target and horizon; baseline publication times are
recorded because V2 and the challenger have different refresh schedules.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import TZ,VAT,scores,unit_scores
from train_weather_challenger import prior_prices,save_json,improvement_gate

SNAPSHOTS=Path("evaluation/weather_challenger/snapshots")
OUTPUT=Path("docs/forecast-weather-challenger-evaluation.json")


def read(path):
    try:return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:return None


def target_date(stamp):
    return pd.Timestamp(stamp).tz_convert(TZ).date()


def published_cutoff(date):
    # Conservative previous Finnish calendar day at noon, before market
    # publication. Treat output after this as non-independent.
    return (pd.Timestamp(date).tz_localize(TZ)-pd.DateOffset(days=1)+pd.Timedelta(hours=12)).tz_convert("UTC")


def same_issue(obj,origin):
    if not obj or "updated" not in obj:return False
    return str(target_date(obj["updated"]))==origin


def snapshot(challenger,v2,extended,folder=SNAPSHOTS):
    origin=challenger["origin"]
    path=Path(folder)/f"{origin}.json"
    if path.exists():return path
    if not same_issue(challenger,origin):raise ValueError("Challenger publication date mismatch")
    # Copy only comparable available forecasts; do not overwrite a saved issue.
    v2_pair=(v2 if same_issue(v2,origin) else None)
    long_pair=(extended if extended and extended.get("origin")==origin and same_issue(extended,origin) else None)
    snap={"origin":origin,"challenger_updated":challenger["updated"],
          "v2_updated":v2_pair["updated"] if v2_pair else None,
          "extended_updated":long_pair["updated"] if long_pair else None,
          "challenger_hourly":challenger["hourly"],"challenger_days":challenger["days"],
          "v2_hourly":v2_pair["forecast_hourly"] if v2_pair else [],
          "extended_days":long_pair["days"] if long_pair else []}
    save_json(path,snap);return path


def rows_for(s,actual,daily,now):
    rows=[]
    # Restrict evaluated targets to actually completed local days and both
    # predictions made before the conservative day-ahead publication cutoff.
    complete=now.tz_convert(TZ).date()
    # Additional 15 minutes conservatively allows output publication latency.
    c=pd.Timestamp(s["challenger_updated"])+pd.Timedelta(minutes=15)
    for kind,other_time,other_rows,challenger_rows in [
        ("hourly",s["v2_updated"],s["v2_hourly"],s["challenger_hourly"]),
        ("daily",s["extended_updated"],s["extended_days"],s["challenger_days"])]:
        if not other_time:continue
        issued=max(c,pd.Timestamp(other_time)+pd.Timedelta(minutes=15))
        other={}
        for r in other_rows:
            key=pd.Timestamp(r["start"]) if kind=="hourly" else r["date"]
            other[key]=r
        for r in challenger_rows:
            key=pd.Timestamp(r["start"]) if kind=="hourly" else r["date"]
            d=target_date(key) if kind=="hourly" else pd.Timestamp(key).date()
            if key not in other or d>=complete or issued>=published_cutoff(d):continue
            base=other[key]
            if int(base.get("day",base.get("lead",-1)))!=int(r["lead"]):continue
            a=actual.get(key,np.nan) if kind=="hourly" else daily.get(pd.Timestamp(key),np.nan)
            if not np.isfinite([a,r["price"],base["price"]]).all():continue
            rows.append({"kind":kind,"origin":s["origin"],"target":str(d),"lead":r["lead"],
                         "actual":a*VAT,"candidate":r["price"],"baseline":base["price"]})
    return rows


def metrics(df,p):
    x=scores(df.actual,df[p])
    return {k:round(v,3) if k!="n" else v for k,v in x.items()}


def summarize(data,kind):
    df=data[data.kind==kind] if len(data) else data
    if df.empty:return {"paired_origins":0,"target_days":0,"n":0,"by_lead":[],"status":"collecting"}
    base=metrics(df,"baseline");candidate=metrics(df,"candidate")
    by=[]
    for lead,g in df.groupby("lead"):
        by.append({"lead":int(lead),"origins":int(g.origin.nunique()),"candidate":metrics(g,"candidate"),"baseline":metrics(g,"baseline")})
    ready=(df.origin.nunique()>=28 and df.target.nunique()>=30 and
           len(by)==(5 if kind=="hourly" else 9) and min(r["origins"] for r in by)>=20)
    pass_gate=(ready and improvement_gate(base,candidate) and
               all(r["candidate"]["mae"]<=1.05*r["baseline"]["mae"] for r in by))
    return {"paired_origins":int(df.origin.nunique()),"target_days":int(df.target.nunique()),
        "n":len(df),"candidate":candidate,"baseline":base,"by_lead":by,
        "status":"eligible_for_review" if pass_gate else "keep_shadow" if ready else "collecting",
        "mae_improvement_pct":round(100*(1-candidate["mae"]/base["mae"]),2) if base["mae"] else None}


def evaluate(challenger,history,v2,extended,folder=SNAPSHOTS,output=OUTPUT,now=None):
    now=pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    snapshot(challenger,v2,extended,folder)
    actual,daily=prior_prices(pd.read_csv(history),now)
    rows=[]
    for path in sorted(Path(folder).glob("????-??-??.json")):
        s=read(path)
        # Rolling 120-day comparison; snapshots remain immutable for later audit.
        if (now.tz_convert(TZ).date()-pd.Timestamp(s["origin"]).date()).days>120:continue
        rows.extend(rows_for(s,actual,daily,now))
    data=pd.DataFrame(rows,columns=["kind","origin","target","lead","actual","candidate","baseline"])
    result={"updated":now.isoformat(),"status":"shadow_only","unit":"snt/kWh",
        "snapshots":len(list(Path(folder).glob("????-??-??.json"))),
        "hourly":summarize(data,"hourly"),"daily":summarize(data,"daily"),
        "note":"Paired same issue date and target. Publication times differ; each forecast must predate both the target and conservative market cutoff. The evaluation gate recommends review, never changes production."}
    save_json(output,result);print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="history/prices.csv")
    p.add_argument("--challenger",default="docs/forecast-weather-challenger.json")
    p.add_argument("--v2",default="docs/forecast-v2.json")
    p.add_argument("--extended",default="docs/forecast-extended.json")
    p.add_argument("--folder",default=str(SNAPSHOTS));p.add_argument("--output",default=str(OUTPUT))
    args=p.parse_args()
    evaluate(read(args.challenger),args.history,read(args.v2),read(args.extended),args.folder,args.output)
