"""Private Nordic research. Compare on matched rows; no production output."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from collect_nordic_weather import load as load_nordic,FEATURES as WEATHER_N
from nordic_market_features import hydro_context,nuclear_context,HYDRO,NUCLEAR
from train_nordic_weather_shadow import attach
from train_weather_challenger import (load_prices,prior_prices,load_weather,frames,split,fit,measure,
    save_json,improvement_gate,v2_comparison,HOURLY_FEATURES,DAILY_FEATURES)

def prepare(as_of):
    now=pd.Timestamp(as_of).tz_convert("UTC");issue=now.tz_localize(None).normalize()
    actual,daily=prior_prices(load_prices("history/prices.csv",now,True),now)
    weather=load_weather();weather=weather[weather.origin<=issue]
    short,long=frames(weather,actual,daily)
    nordic=load_nordic();nordic=nordic[nordic.origin<=issue].copy()
    short,long,audit=attach(short,long,weather,nordic)
    origins=weather.origin.unique()
    hydro,ha=hydro_context(origins)
    nuclear,na=nuclear_context(origins)
    nuclear_d=nuclear.groupby(["origin","date"],as_index=False)[NUCLEAR].mean()
    short=short.merge(hydro,on="origin",validate="many_to_one").merge(nuclear[["origin","target"]+NUCLEAR],on=["origin","target"],validate="one_to_one")
    long=long.merge(hydro,on="origin",validate="many_to_one").merge(nuclear_d,on=["origin","date"],validate="one_to_one")
    audit.update({"hydro":ha,"nuclear":na})
    print("Prepared",json.dumps(audit),flush=True)
    return short,long,issue,audit

def evaluate(df,base_features,issue,hourly):
    nweather=["day_"+f for f in WEATHER_N]+(WEATHER_N if hourly else [])
    variants={"weather":base_features,"nordic_weather":base_features+nweather,
              "hydro":base_features+HYDRO,"swedish_nuclear":base_features+NUCLEAR,
              "nordic_all":base_features+nweather+HYDRO+NUCLEAR}
    data=df.dropna(subset=["actual","recent7","recent30","price_baseline"]).copy()
    tr,val,tf,te,first_val,first_test=split(data,issue)
    # Hydro missingness is preserved for genuine gaps (never fill from future).
    # All variants including baseline use the same origin/target rows.
    report={"kind":"hourly_1_5" if hourly else "daily_6_14","n":len(te),
         "validation_start":str(first_val.date()),"test_start":str(first_test.date()),"test_last_origin":str(te.origin.max().date()),
         "test_origins":int(te.origin.nunique()),"test_target_days":int(te.date.nunique()),"training_origins":int(tf.origin.nunique()),
         "training_rows":len(tf),"validation":{},"test":{}}
    val_preds={};preds={}
    for name,f in variants.items():
        p=fit(tr,f,"absolute_error").predict(val[f]);val_preds[name]=p
        report["validation"][name]=measure(val,p);print(report["kind"],"validation",name,report["validation"][name],flush=True)
    valid=report["validation"];eligible=[k for k in variants if k!="weather" and improvement_gate(valid["weather"],valid[k])]
    selected=min(eligible,key=lambda k:valid[k]["mae"]) if eligible else "weather"
    report["validation_selected"]=selected
    # Evaluate all variants for diagnostic insight, not post-hoc promotion.
    for name,f in variants.items():
        p=fit(tf,f,"absolute_error").predict(te[f]);preds[name]=p
        report["test"][name]=measure(te,p);print(report["kind"],"test",name,report["test"][name],flush=True)
    base=report["test"]["weather"];report["test_pct"]={k:round(100*(1-v["mae"]/base["mae"]),2) for k,v in report["test"].items()}
    report["historical_gate_passed"]=selected!="weather" and improvement_gate(base,report["test"][selected])
    report["price_baseline"]=measure(te,te.price_baseline)
    report["by_lead"]=[]
    for lead,g in te.assign(**preds).groupby("lead"):
        report["by_lead"].append({"lead":int(lead),**{k:measure(g,g[k]) for k in variants}})
    if hourly:report["v2_paired"]={k:v2_comparison(te,p) for k,p in preds.items()}
    return report

def run(as_of,output):
    short,long,issue,audit=prepare(as_of)
    report={"as_of":as_of,"status":"research_only_no_production_change","coverage":audit,
     "method":"Same fixed absolute-loss HGB and matched chronological splits. Nordic 00 UTC GFS exact runs as of 08 UTC; older fixed-lead forecasts only for training; weekly hydrology delayed by seven days (and NVE release schedule buffer); UMM generation restrictions latest revision as of 08 UTC.",
     "limitations":"Hydrology archive may contain later revisions; weekly fill not future inflow. Sparse representative weather sites not true capacity-weighted generation or consumption. UMM reports are not complete physical availability. Prior holdout period already inspected: exploratory, prospective validation needed. Actual future capacity never used.",
     "daily":evaluate(long,DAILY_FEATURES,issue,False),"hourly":evaluate(short,HOURLY_FEATURES,issue,True)}
    save_json(Path(output),report);print("Saved",output,flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--as-of",required=True);p.add_argument("--output",default="evaluation/nordic_market_experiment.json")
    a=p.parse_args();run(a.as_of,a.output)
