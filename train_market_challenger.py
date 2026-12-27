"""One private historical UMM research experiment. Never publishes forecasts.
Matches the existing weather architecture; only added features differ.
Public output contains aggregate metrics, no records, forecasts or raw features.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from market_outage_features import load_revisions,features_by_origin,GEN,BORDER,FEATURES
from train_weather_challenger import (load_prices, prior_prices, load_weather, frames, split,
    fit, measure, save_json, improvement_gate, v2_comparison,v2_pairs,HOURLY_FEATURES,DAILY_FEATURES)

PRIVATE=Path("experiments/market_private")

def evaluate(df,base_features,issue,hourly):
    data=df.dropna(subset=["actual","recent7","recent30","price_baseline"]).copy()
    tr,val,tf,te,first_val,first_test=split(data,issue)
    variants={"weather":base_features,"generation":base_features+GEN,
              "border":base_features+BORDER,"both":base_features+FEATURES}
    validation={};preds={};report={"kind":"hourly_1_5" if hourly else "daily_6_14",
        "validation_first_origin":str(first_val.date()),"test_first_origin":str(first_test.date()),
        "test_last_origin":str(te.origin.max().date()),"test_target_days":int(te.date.nunique()),
        "n":len(te),"training_origins":int(tf.origin.nunique()),"validation":validation,"test":{}}
    for name,f in variants.items():
        m=fit(tr,f,"absolute_error");p=m.predict(val[f])
        validation[name]=measure(val,p)
        print(report["kind"],"validation",name,validation[name],flush=True)
    eligible=[name for name in ("generation","border","both") if improvement_gate(validation["weather"],validation[name])]
    selected=min(eligible,key=lambda x:validation[x]["mae"]) if eligible else "weather"
    report["validation_selected"]=selected
    # All variants are exploratory test comparisons, not retrospective selection.
    for name,f in variants.items():
        m=fit(tf,f,"absolute_error");pred=m.predict(te[f]);preds[name]=pred
        report["test"][name]=measure(te,pred)
        print(report["kind"],"test",name,report["test"][name],flush=True)
    base=report["test"]["weather"]
    report["test_improvement_pct"]={k:round(100*(1-v["mae"]/base["mae"]),2) for k,v in report["test"].items()}
    report["gate_passed"]=selected!="weather" and improvement_gate(base,report["test"][selected])
    report["per_lead"]=[]
    for lead,g in te.assign(**{k:p for k,p in preds.items()}).groupby("lead"):
        report["per_lead"].append({"lead":int(lead),**{k:measure(g,g[k]) for k in variants}})
    if hourly:
        report["v2_paired"]={k:v2_comparison(te,p) for k,p in preds.items()}
    return report

def residual_experiment(hourly,issue):
    # Archived V2 predictions cover a much shorter overlap than the UMM history.
    # Fit only on settled earlier predictions; small samples are exploratory.
    paired=v2_pairs(hourly,hourly.price_baseline).drop(columns="candidate")
    paired=paired.merge(hourly[["origin","target"]+FEATURES],on=["origin","target"],validate="one_to_one")
    paired=paired.dropna(subset=["actual","v2"]+FEATURES)
    first_test=issue-pd.Timedelta(days=70)
    first_val=first_test-pd.Timedelta(days=25)
    tr=paired[paired.date<first_val];va=paired[(paired.origin>=first_val)&(paired.date<first_test)]
    tf=paired[paired.date<first_test];te=paired[paired.origin>=first_test]
    if min(tr.date.nunique(),va.date.nunique(),te.date.nunique())<10:
        return {"note":"Insufficient independent archived V2 remainder","training_days":int(tr.date.nunique()),
            "validation_days":int(va.date.nunique()),"test_days":int(te.date.nunique())}
    def apply(train,test,features):
        if not features:return test.v2.to_numpy()
        # MW→GW; strong fixed regularization, no model selection on test.
        model=Ridge(alpha=200,fit_intercept=True)
        model.fit(train[features]/1000,train.actual-train.v2)
        return test.v2.to_numpy()+model.predict(test[features]/1000)
    variants={"v2":[],"generation":GEN,"border":BORDER,"both":FEATURES}
    val={k:measure(va,apply(tr,va,f)) for k,f in variants.items()}
    selected=min([k for k in variants if k=="v2" or improvement_gate(val["v2"],val[k])],key=lambda k:val[k]["mae"])
    test={k:measure(te,apply(tf,te,f)) for k,f in variants.items()}
    return {"training_days":int(tr.date.nunique()),"validation_days":int(va.date.nunique()),
        "test_days":int(te.date.nunique()),"n":len(te),"validation":val,"selected":selected,"test":test,
        "gate_passed":selected!="v2" and improvement_gate(test["v2"],test[selected]),
        "note":"Archived V2 forecasts are not identical real-time weather replays. Regularized residual correction, exploratory only."}

def run(as_of,output):
    now=pd.Timestamp(as_of).tz_convert("UTC");issue=now.tz_localize(None).normalize()
    actual,daily=prior_prices(load_prices("history/prices.csv",now,True),now)
    weather=load_weather();weather=weather[weather.origin<=issue]
    short,long=frames(weather,actual,daily)
    revisions,audit=load_revisions(PRIVATE/"umm_fi_revisions.jsonl")
    market=features_by_origin(revisions,weather.origin.unique())
    mh=market[["origin","target"]+FEATURES]
    md=market.groupby(["origin","date"],as_index=False)[FEATURES].mean()
    short=short.merge(mh,on=["origin","target"],how="left",validate="one_to_one")
    long=long.merge(md,on=["origin","date"],how="left",validate="one_to_one")
    if short[FEATURES].isna().any().any() or long[FEATURES].isna().any().any():raise ValueError("Missing complete market feature grid")
    print("Prepared",len(short),"hourly",len(long),"daily rows",audit,flush=True)
    report={"as_of":now.isoformat(),"status":"research_only_no_production_change","coverage":audit,
            "method":"Latest active publication revision at 08 UTC issue day. Conservative deduplication by production asset/border and 15-minute weighted MW. No realized future capacity. Identical absolute-loss weather model for baseline and all variants.",
            "limitations":"Previously inspected historical period; exploratory, not a fresh independent holdout. Weather before exact-run archive uses conservative fixed-lead prior for training only. UMM notices are a proxy, not actual market capacity. Nord Pool raw data not redistributed.",
            "hourly":evaluate(short,HOURLY_FEATURES,issue,True),"daily":evaluate(long,DAILY_FEATURES,issue,False),
            "v2_residual":residual_experiment(short,issue)}
    save_json(Path(output),report);print("Saved aggregate results",output,flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--as-of",required=True);p.add_argument("--output",default="evaluation/umm_market_experiment.json")
    a=p.parse_args();run(a.as_of,a.output)
