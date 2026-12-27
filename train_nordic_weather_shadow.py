"""Non-commercial research shadow: regional weather only, no UMM or hydro inputs.
Never replaces the stable V2 or the existing 6–14 day forecast.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from collect_nordic_weather import load as load_nordic,FEATURES as WEATHER_N,CACHE as NORDIC_CACHE
from collect_gfs_runs import latest_issue,CACHE
from train_weather_challenger import (load_prices,prior_prices,load_weather,frames,split,fit,measure,
    save_json,live_rows,improvement_gate,HOURLY_FEATURES,TZ,v2_comparison)
from evaluate_weather_challenger import evaluate,read

FEATURES=HOURLY_FEATURES+["day_"+x for x in WEATHER_N]+WEATHER_N
OUTPUT=Path("docs/forecast-nordic-weather-shadow.json")
EVALUATION=Path("docs/forecast-nordic-weather-shadow-evaluation.json")
SNAPSHOTS=Path("evaluation/nordic_weather_shadow/snapshots")

def attach(short,long,weather,nordic):
    check=weather[["origin","target","exact_run"]].merge(nordic[["origin","target","exact_run"]],
        on=["origin","target"],how="left",suffixes=("_fi","_n"),validate="one_to_one")
    exact=check[check.exact_run_fi==1]
    if exact.exact_run_n.isna().any():raise ValueError("Missing complete exact-run Nordic data matching Finnish archive")
    common=check.dropna(subset=["exact_run_n"])
    if (common.exact_run_fi!=common.exact_run_n).any():raise ValueError("Weather archive vintage mismatch")
    n=nordic.copy();n["date"]=n.target.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    g=n.groupby(["origin","date"],sort=False)
    nd=g[WEATHER_N].mean().rename(columns={f:"day_"+f for f in WEATHER_N}).reset_index()
    nd["hours"]=g.size().to_numpy()
    local=nd.date.dt.tz_localize(TZ);expected=(local+pd.DateOffset(days=1)-local).dt.total_seconds()/3600
    nd=nd[nd.hours==expected].drop(columns="hours")
    original=(len(short),len(long))
    short=short.merge(n[["origin","target"]+WEATHER_N],on=["origin","target"],validate="one_to_one").merge(nd,on=["origin","date"],validate="many_to_one")
    long=long.merge(nd,on=["origin","date"],validate="one_to_one")
    audit={"fi_weather_rows":len(weather),"nordic_weather_rows":len(n),"exact_origins":int(exact.origin.nunique()),
        "older_forecast_missing_rows":int(check[check.exact_run_fi==0].exact_run_n.isna().sum()),
        "original_hourly_rows":original[0],"common_hourly_rows":len(short),"original_daily_rows":original[1],"common_daily_rows":len(long)}
    return short,long,audit

def run(history="history/prices.csv",cache=CACHE,nordic_cache=NORDIC_CACHE,output=OUTPUT,
        evaluation=EVALUATION,snapshots=SNAPSHOTS,v2="docs/forecast-v2.json",refresh=True,now=None):
    now=pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    issue=pd.Timestamp(latest_issue(now))
    if issue.date()!=now.tz_convert(TZ).date():raise ValueError("Run must occur after 08 UTC, before midnight in Finland")
    raw=load_prices(history,now,refresh)
    actual,daily=prior_prices(raw,now)
    latest=daily.loc[:issue-pd.Timedelta(days=1)].last_valid_index()
    if latest is None or (issue-latest).days>2:raise ValueError("Missing recent Finnish daily prices")
    weather=load_weather(cache);nordic=load_nordic(nordic_cache)
    # Both archives lack this documented original-run outage.
    bad=pd.Timestamp("2026-06-11")
    weather=weather[(weather.origin<=issue)&(weather.origin!=bad)]
    nordic=nordic[(nordic.origin<=issue)&(nordic.origin!=bad)]
    short,long=frames(weather,actual,daily)
    short,_,audit=attach(short,long,weather,nordic)
    data=short.dropna(subset=["actual","recent7","recent30","price_baseline"]).copy()
    tr,val,tf,te,first_val,first_test=split(data,issue)
    validation={};preds={};metrics={}
    # Fixed model, no post-test hyperparameter changes. Same windows as research.
    for name,features in [("finnish_weather",HOURLY_FEATURES),("nordic_weather",FEATURES)]:
        validation[name]=measure(val,fit(tr,features,"absolute_error").predict(val[features]))
        p=fit(tf,features,"absolute_error").predict(te[features]);preds[name]=p;metrics[name]=measure(te,p)
        print(name,"validation",validation[name],"test",metrics[name],flush=True)
    tested=te.copy();tested["residual"]=tested.actual-preds["nordic_weather"]
    paired=v2_comparison(te,preds["nordic_weather"])
    full=data[data.date<issue]
    live=fit(full,FEATURES,"absolute_error")
    hourly=live_rows(short,FEATURES,live,tested,True,issue)
    generated=pd.Timestamp.now(tz="UTC")
    # Never backdate a prospective prediction. After-midnight runs fail closed.
    if generated.tz_convert(TZ).date()!=issue.date():raise ValueError("Issue date changed during training; rerun")
    out={"updated":generated.isoformat(),"origin":str(issue.date()),"gfs_run":issue.strftime("%Y-%m-%dT00:00:00Z"),
         "predictors_available_by":issue.strftime("%Y-%m-%dT08:00:00Z"),"model":"experimental_nordic_weather_shadow",
         "country":"FI","unit":"snt/kWh","vat_included":True,"status":"shadow_only","price_data_through":str(latest.date()),
         "coverage":audit,"hourly":hourly,"days":[],"validation":validation,"test":metrics,"paired_v2":paired,
         "historical_gate_vs_finnish_weather":improvement_gate(metrics["finnish_weather"],metrics["nordic_weather"]),
         "note":"Research only. Fixed architecture retrained on settled prices; no promotion. Backtest period previously inspected. Historical residual intervals are not coverage guarantees.",
         "source":"Open-Meteo / NOAA GFS, CC BY 4.0; https://open-meteo.com/ — transformed temperature and wind proxies, not actual wind generation."}
    save_json(output,out)
    evaluate(out,history,read(v2),None,Path(snapshots),Path(evaluation))
    print("Saved Nordic shadow, never changes V2",flush=True)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="history/prices.csv");p.add_argument("--output",default=str(OUTPUT))
    p.add_argument("--evaluation",default=str(EVALUATION));p.add_argument("--snapshots",default=str(SNAPSHOTS))
    p.add_argument("--no-refresh",action="store_true");a=p.parse_args()
    run(history=a.history,output=Path(a.output),evaluation=Path(a.evaluation),snapshots=Path(a.snapshots),refresh=not a.no_refresh)
