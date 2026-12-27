"""Publish a separate experimental horizon-blend and high-price risk forecast.
Both inputs must be same Finnish issue day, no automatic promotion. Snapshot
immutable first publication per day; prospective metrics never include prices
known at the time either component or the ensemble was published.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from forecast_extended import VAT,TZ
from train_weather_challenger import save_json,improvement_gate
from evaluate_weather_challenger import read,published_cutoff,target_date,same_issue
from ensemble_research import prepare,fit_risk,price_stats,event_metrics,SPIKE,labels,CONFIG
from train_nordic_weather_shadow import FEATURES

OUTPUT=Path("docs/forecast-ensemble-shadow.json")
EVALUATION=Path("docs/forecast-ensemble-shadow-evaluation.json")
SNAPSHOTS=Path("evaluation/ensemble_shadow/snapshots")

def aware(value):
    t=pd.Timestamp(value)
    if t.tzinfo is None:raise ValueError("Timestamp must be timezone aware")
    return t.tz_convert("UTC")

def assemble(v2,nordic,risk,config,generated,training_rate):
    """Match complete identical UTC hours and true local calendar lead."""
    origin=nordic["origin"];now=aware(generated)
    if not same_issue(v2,origin) or not same_issue(nordic,origin) or str(now.tz_convert(TZ).date())!=origin:
        raise ValueError("Missing or stale component for the same issue day")
    v2at=aware(v2["updated"]);nat=aware(nordic["updated"])
    if max(v2at,nat)>now:raise ValueError("Future component timestamp")
    if float(config["spike_price_snt_kwh_incl_vat"])!=SPIKE:raise ValueError("Spike definition mismatch")
    w={int(k):float(v) for k,v in config["nordic_weight_by_lead"].items()}
    alt={int(k):float(v) for k,v in config["validation_weighted_by_lead"].items()}
    if any(set(z)!=set(range(1,6)) or any(not 0<=x<=1 for x in z.values()) for z in (w,alt)):raise ValueError("Invalid frozen weights")
    other={}
    for r in v2["forecast_hourly"]:
        key=aware(r["start"])
        if key in other:raise ValueError("Duplicate V2 hour")
        other[key]=r
    expected=pd.date_range(pd.Timestamp(origin).tz_localize(TZ)+pd.DateOffset(days=1),
        pd.Timestamp(origin).tz_localize(TZ)+pd.DateOffset(days=6),freq="h",inclusive="left").tz_convert("UTC")
    rows=[];seen=set()
    for r in nordic["hourly"]:
        k=aware(r["start"]);lead=(target_date(k)-pd.Timestamp(origin).date()).days
        if k not in other or k in seen or int(r["lead"])!=lead or lead not in w:raise ValueError("Component target mismatch")
        b=other[k]
        if int(b.get("day",b.get("lead",-1)))!=lead or aware(r["end"])!=k+pd.Timedelta(hours=1) or aware(b["end"])!=k+pd.Timedelta(hours=1):
            raise ValueError("Component lead or interval mismatch")
        x=float(b["price"]);n=float(r["price"]);pr=float(risk[k])
        if not np.isfinite([x,n,pr]).all() or not 0<=pr<=1:raise ValueError("Invalid component or risk probability")
        seen.add(k)
        independent=max(now,v2at,nat)+pd.Timedelta(minutes=15)<published_cutoff(target_date(k))
        rows.append({"start":k.isoformat(),"end":(k+pd.Timedelta(hours=1)).isoformat(),"lead":lead,
           "price":round((1-w[lead])*x+w[lead]*n,3),"v2_price":x,"nordic_price":n,
           "nordic_weight":w[lead],"validation_weighted_price":round((1-alt[lead])*x+alt[lead]*n,3),
           "validation_weighted_nordic_weight":alt[lead],"spike_probability":round(pr,5),
           "spike_alert":bool(pr>=config["risk_alert_probability"]),"prepublication":bool(independent)})
    if seen!=set(expected):raise ValueError("Incomplete 5-day component grid")
    rows.sort(key=lambda r:r["start"])
    return {"updated":now.isoformat(),"origin":origin,"v2_updated":v2at.isoformat(),"nordic_updated":nat.isoformat(),
        "country":"FI","unit":"snt/kWh","vat_included":True,"model":config["version"],"status":"shadow_only",
        "weights":w,"validation_weighted_weights":alt,"spike_price_snt_kwh_incl_vat":SPIKE,"risk_alert_probability":config["risk_alert_probability"],
        "training_event_rate":float(training_rate),"hourly":rows,
        "package_versions":{"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__},
        "note":"Experimental probability of hourly average price >= threshold. Uncalibrated classifier score; not a guaranteed probability. Price blend, not a confidence interval. No production change."}

def snapshot(obj,folder=SNAPSHOTS):
    path=Path(folder)/f"{obj['origin']}.json"
    if not path.exists():save_json(path,obj)
    return path

def settled_rows(obj,actual,now):
    if obj["status"]!="shadow_only" or obj["spike_price_snt_kwh_incl_vat"]!=SPIKE:return []
    issued=max(aware(obj["updated"]),aware(obj["v2_updated"]),aware(obj["nordic_updated"]))+pd.Timedelta(minutes=15)
    rows=[]
    for r in obj["hourly"]:
        k=aware(r["start"]);d=target_date(k)
        if d>=now.tz_convert(TZ).date() or issued>=published_cutoff(d):continue
        if (d-pd.Timestamp(obj["origin"]).date()).days!=int(r["lead"]):raise ValueError("Corrupt snapshot lead")
        a=actual.get(k,np.nan)
        if not np.isfinite([a,r["price"],r["v2_price"],r["nordic_price"],r["validation_weighted_price"],r["spike_probability"]]).all():continue
        rows.append({"origin":obj["origin"],"target":str(d),"lead":r["lead"],"actual":a*VAT,
            "hybrid":r["price"],"v2":r["v2_price"],"nordic":r["nordic_price"],"validation_weighted":r["validation_weighted_price"],"risk":r["spike_probability"],
            "alert":r["spike_alert"],"base_rate":obj["training_event_rate"]})
    return rows

def metrics(df,k):
    d=pd.DataFrame({"actual":df.actual/VAT})
    return price_stats(d,df[k].to_numpy()/VAT)

def summarize(df,config):
    if df.empty:return {"status":"collecting","paired_origins":0,"target_days":0,"n":0,"by_lead":[]}
    price={k:metrics(df,k) for k in ("v2","nordic","hybrid","validation_weighted")}
    by=[]
    for lead,g in df.groupby("lead"):
        by.append({"lead":int(lead),"origins":int(g.origin.nunique()),**{k:metrics(g,k) for k in price}})
    ready=df.origin.nunique()>=28 and df.target.nunique()>=30 and len(by)==5 and min(x["origins"] for x in by)>=20
    # Extra tail-error protection. Never automatically replaces V2.
    a,b=price["v2"],price["hybrid"]
    gate=ready and improvement_gate(a,b) and b["absolute_error_ge_10_pct"]<=a["absolute_error_ge_10_pct"] and all(
        x["hybrid"]["mae"]<=1.05*x["v2"]["mae"] for x in by)
    y=(df.actual.to_numpy()>=SPIKE).astype(int);threshold=config["risk_alert_probability"]
    risk={"classifier":event_metrics(y,df.risk,threshold),
        "constant_rate_baseline":event_metrics(y,df.base_rate,threshold),
        "v2_point_threshold":event_metrics(y,(df.v2>=SPIKE).astype(float),.5)}
    return {"status":"eligible_for_review" if gate else "keep_shadow" if ready else "collecting",
        "paired_origins":int(df.origin.nunique()),"target_days":int(df.target.nunique()),"n":len(df),
        "price":price,"by_lead":by,"risk":risk}

def run(history="history/prices.csv",output=OUTPUT,evaluation=EVALUATION,folder=SNAPSHOTS,
        v2_path="docs/forecast-v2.json",nordic_path="docs/forecast-nordic-weather-shadow.json",config_path=CONFIG):
    now=pd.Timestamp.now(tz="UTC")
    v2=read(v2_path);nordic=read(nordic_path);config=read(config_path)
    if not all([v2,nordic,config]):raise ValueError("Missing model inputs")
    short,data,actual,issue,audit=prepare(now,history)
    if str(issue.date())!=nordic["origin"]:raise ValueError("Nordic forecast is not current issue")
    full=data[data.date<issue]
    model=fit_risk(full)
    live=short[short.origin==issue]
    risk=dict(zip(live.target,model.predict_proba(live[FEATURES])[:,1]))
    generated=pd.Timestamp.now(tz="UTC")
    obj=assemble(v2,nordic,risk,config,generated,float(labels(full).mean()))
    save_json(output,obj);snapshot(obj,folder)
    rows=[]
    for p in sorted(Path(folder).glob("????-??-??.json")):
        s=read(p)
        if (generated.tz_convert(TZ).date()-pd.Timestamp(s["origin"]).date()).days<=120:
            rows.extend(settled_rows(s,actual,generated))
    data=pd.DataFrame(rows)
    result={"updated":generated.isoformat(),"status":"shadow_only","snapshots":len(list(Path(folder).glob("????-??-??.json"))),
        "hourly":summarize(data,config),"note":"Same issue, target and lead, completed prices; all component forecasts predate conservative publication cutoff. Review gate only."}
    save_json(evaluation,result);print(json.dumps(result),flush=True)
    return obj

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--history",default="history/prices.csv");p.add_argument("--output",default=str(OUTPUT))
    p.add_argument("--evaluation",default=str(EVALUATION));p.add_argument("--snapshots",default=str(SNAPSHOTS))
    a=p.parse_args();run(a.history,Path(a.output),Path(a.evaluation),Path(a.snapshots))
