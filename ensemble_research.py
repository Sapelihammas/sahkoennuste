"""Exploratory historical ensemble and high-price probability experiment.
No production change; V2 archive is not an identical issue-time replay.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
from forecast_extended import VAT,TZ
from train_weather_challenger import (load_prices,prior_prices,load_weather,frames,split,fit,measure,
    save_json,model_weights,v2_pairs,improvement_gate)
from train_nordic_weather_shadow import attach,FEATURES
from collect_nordic_weather import load as load_nordic

SPIKE=20.0 # VAT-inclusive snt/kWh, hourly average not 15-minute maxima
FIXED={1:0.,2:0.,3:.5,4:.5,5:.75}
CONFIG=Path("evaluation/ensemble_shadow_config.json")
REPORT=Path("evaluation/ensemble_experiment.json")

def prepare(now,history="history/prices.csv",refresh=True):
    issue=now.tz_convert(TZ).tz_localize(None).normalize()
    actual,daily=prior_prices(load_prices(history,now,refresh),now)
    latest=daily.loc[:issue-pd.Timedelta(days=1)].last_valid_index()
    if latest is None or (issue-latest).days>2:raise ValueError("Missing settled price history")
    weather=load_weather();nordic=load_nordic()
    bad=pd.Timestamp("2026-06-11")
    weather=weather[(weather.origin<=issue)&(weather.origin!=bad)]
    nordic=nordic[(nordic.origin<=issue)&(nordic.origin!=bad)]
    short,long=frames(weather,actual,daily)
    short,_,audit=attach(short,long,weather,nordic)
    data=short.dropna(subset=["actual","recent7","recent30","price_baseline"]).copy()
    return short,data,actual,issue,audit

def price_stats(df,p):
    m=measure(df,p);err=np.abs(np.asarray(p)-df.actual.to_numpy())*VAT
    m["absolute_error_ge_10_pct"]=round(100*np.mean(err>=10),3)
    high=df.actual.to_numpy()*VAT>=SPIKE
    m["high_price_hours"]=int(high.sum())
    m["high_price_mae"]=round(float(err[high].mean()),3) if high.any() else None
    return m

def weights_prediction(paired,weights):
    w=paired.lead.map(weights).to_numpy()
    if not np.isfinite(w).all():raise ValueError("Missing lead weight")
    return paired.v2.to_numpy()*(1-w)+paired.candidate.to_numpy()*w

def select_weights(val):
    # Predefined regular grid; earlier validation only. Each lead requires
    # >=20 target days, >=2% MAE reduction and no worsening of RMSE vs V2.
    result={}
    for lead in range(1,6):
        a=val[val.lead==lead]
        if a.date.nunique()<20:result[lead]=0.;continue
        b=measure(a,a.v2);options=[(b["mae"],0.)]
        for w in (.25,.5,.75,1.):
            m=measure(a,(1-w)*a.v2+w*a.candidate)
            if m["mae"]<=.98*b["mae"] and m["rmse"]<=b["rmse"]:options.append((m["mae"],w))
        result[lead]=min(options)[1]
    return result

def blend_report(val,te):
    weights={"v2":{l:0. for l in range(1,6)},"nordic":{l:1. for l in range(1,6)},
             "fixed_horizon":FIXED,"validation_weighted":select_weights(val)}
    validation={k:price_stats(val,weights_prediction(val,w)) for k,w in weights.items()}
    test={k:price_stats(te,weights_prediction(te,w)) for k,w in weights.items()}
    # A frozen candidate chosen only on validation, not on the previously
    # inspected historical test. If none qualify, follow the conservative
    # prior fixed hypothesis prospectively as research, not a promotion.
    eligible=[k for k in ("fixed_horizon","validation_weighted") if improvement_gate(validation["v2"],validation[k])]
    selected=min(eligible,key=lambda k:validation[k]["mae"]) if eligible else "fixed_horizon"
    by=[]
    for lead,g in te.groupby("lead"):
        by.append({"lead":int(lead),**{k:price_stats(g,weights_prediction(g,w)) for k,w in weights.items()}})
    return {"validation":validation,"test":test,"weights":weights,"selected":selected,
            "validation_gate_passed":selected in eligible,"historical_gate_passed":selected in eligible and improvement_gate(test["v2"],test[selected]),
            "validation_days":int(val.date.nunique()),"test_days":int(te.date.nunique()),"by_lead":by,
            "note":"Exploratory, previously inspected test; V2 archive has different issue-time weather. Fixed rule is a hypothesis; actual future snapshots required."}

def labels(df):return (df.actual.to_numpy()*VAT>=SPIKE).astype(int)

def fit_risk(df):
    model=HistGradientBoostingClassifier(max_iter=120,learning_rate=.055,max_leaf_nodes=16,
        min_samples_leaf=65,l2_regularization=5,random_state=42,early_stopping=False)
    y=labels(df)
    if min(y.sum(),len(y)-y.sum())<100:raise ValueError("Insufficient both high-price and normal training examples")
    model.fit(df[FEATURES],y,sample_weight=model_weights(df))
    return model

def event_metrics(y,p,threshold):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float);alert=p>=threshold
    tp=int(np.sum(alert&(y==1)));fp=int(np.sum(alert&(y==0)));fn=int(np.sum(~alert&(y==1)))
    return {"n":len(y),"events":int(y.sum()),"event_rate_pct":round(100*float(y.mean()),3),
        "alerts":int(alert.sum()),"true_positive":tp,"false_positive":fp,"false_negative":fn,
        "precision":round(tp/(tp+fp),4) if tp+fp else None,"recall":round(tp/(tp+fn),4) if tp+fn else None,
        "brier":round(float(brier_score_loss(y,p)),6),
        "average_precision":round(float(average_precision_score(y,p)),5) if 0<y.sum()<len(y) else None,
        "roc_auc":round(float(roc_auc_score(y,p)),5) if 0<y.sum()<len(y) else None}

def risk_threshold(y,p):
    # Validation only: balance missed expensive hours against false alarms.
    # Require >=10 alerts; choose F1, with precision tie-break. Fixed fallback
    # when validation has too few events to tune a threshold.
    if y.sum()<20:return .5
    candidates=[]
    for t in (.1,.15,.2,.25,.3,.4,.5,.6,.7,.8):
        m=event_metrics(y,p,t)
        if m["alerts"]<10 or m["precision"] is None or not m["recall"]:continue
        f1=2*m["precision"]*m["recall"]/(m["precision"]+m["recall"])
        candidates.append((f1,m["precision"],t))
    return max(candidates)[2] if candidates else .5

def risk_report(tr,val,tf,te,pair_test):
    pv=fit_risk(tr).predict_proba(val[FEATURES])[:,1];threshold=risk_threshold(labels(val),pv)
    pt=fit_risk(tf).predict_proba(te[FEATURES])[:,1]
    yr=labels(te);base=float(labels(tf).mean())
    report={"definition":"hourly average price >=20 snt/kWh incl VAT","threshold":threshold,
        "validation":event_metrics(labels(val),pv,threshold),
        "test":event_metrics(yr,pt,threshold),
        "constant_rate_baseline":event_metrics(yr,np.full(len(yr),base),threshold),
        "by_lead":[]}
    joined=pair_test.merge(te[["origin","target"]].assign(risk=pt),on=["origin","target"],validate="one_to_one")
    y=labels(joined)
    report["paired_v2_test"]={"classifier":event_metrics(y,joined.risk,threshold),
        "v2_point_threshold":event_metrics(y,(joined.v2.to_numpy()*VAT>=SPIKE).astype(float),.5),
        "nordic_point_threshold":event_metrics(y,(joined.candidate.to_numpy()*VAT>=SPIKE).astype(float),.5)}
    for lead,g in te.assign(prob=pt).groupby("lead"):
        report["by_lead"].append({"lead":int(lead),**event_metrics(labels(g),g.prob,threshold)})
    return report

def run(as_of,report_path=REPORT,config_path=CONFIG):
    now=pd.Timestamp(as_of).tz_convert("UTC")
    short,data,actual,issue,audit=prepare(now)
    tr,val,tf,te,first_val,first_test=split(data,issue)
    v=fit(tr,FEATURES,"absolute_error").predict(val[FEATURES])
    p=fit(tf,FEATURES,"absolute_error").predict(te[FEATURES])
    a,b=v2_pairs(val,v),v2_pairs(te,p)
    print("Paired:",len(a),len(b),"target days",a.date.nunique(),b.date.nunique(),flush=True)
    if min(a.date.nunique(),b.date.nunique())<25:raise ValueError("Insufficient independent paired dates")
    blend=blend_report(a,b);print("Blend",json.dumps({k:blend[k] for k in ("validation","test","weights","selected","historical_gate_passed")}),flush=True)
    risk=risk_report(tr,val,tf,te,b);print("Risk",json.dumps(risk),flush=True)
    report={"as_of":as_of,"status":"exploratory_no_production_change","coverage":audit,
            "validation_start":str(first_val.date()),"test_start":str(first_test.date()),
            "blend":blend,"risk":risk,"package_versions":{"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__}}
    config={"version":"ensemble_v1","primary":"fixed_horizon","validation_selected":blend["selected"],
        "nordic_weight_by_lead":blend["weights"]["fixed_horizon"],
        "validation_weighted_by_lead":blend["weights"]["validation_weighted"],
        "spike_price_snt_kwh_incl_vat":SPIKE,"risk_alert_probability":risk["threshold"],
        "as_of":as_of,"selection":"Both rules frozen before prospective tracking. Fixed primary is the prior horizon hypothesis; its historical test also reduced RMSE, unlike the validation-selected blend. Archival results are exploratory; not promotion."}
    save_json(report_path,report);save_json(config_path,config)
    return report,config

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--as-of",required=True);a=p.parse_args();run(a.as_of)
