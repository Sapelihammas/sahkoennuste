"""One leakage-safe hourly and one daily weather challenger, shadow only.

Exact GFS 00 UTC runs are evaluated as available at 08 UTC on the issue date.
Older conservative fixed-lead forecasts supplement training only. They are
never used for validation/test or substituted for the exact live forecast.
Price history is restricted to *completed Finnish days* before the issue.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from dateutil.easter import easter
from sklearn.ensemble import HistGradientBoostingRegressor
from forecast_extended import local_daily, VAT, TZ, scores, unit_scores
from collect_gfs_runs import CACHE,FIRST_RUN,fetch_run,latest_issue,read_cached
from collect_gfs_prior import load_prior

WEATHER=["temp","heating","wind","wind_proxy","coastal_wind","solar","wind_spread"]
CONTEXT=["recent1","recent3","recent7","recent14","recent30","recent90","std30","seasonal","blend"]
CALENDAR=["lead","weekday","weekend","holiday","season_sin","season_cos"]
HOUR=["hour_sin","hour_cos","hour_mean1","hour_mean3","hour_mean7","hour_mean28"]
DAILY_WEATHER=[f"day_{x}" for x in WEATHER]+["day_wind_variation","day_min_temp","day_max_temp"]
HOURLY_FEATURES=CONTEXT+CALENDAR+HOUR+WEATHER+DAILY_WEATHER
DAILY_FEATURES=CONTEXT+CALENDAR+DAILY_WEATHER
REFERENCE=Path("models")
OUT=Path("evaluation/weather_challenger")
V2_LABEL="archived V2 out-of-sample predictions; archive used fixed-offset weather, not an identical issue-time replay"


def prior_prices(raw,now):
    raw=raw.copy()
    raw["timestamp"]=pd.to_datetime(raw.startTime,utc=True,format="mixed")
    raw["price_excl_vat"]=pd.to_numeric(raw.price_excl_vat,errors="coerce")
    s=raw.drop_duplicates("timestamp",keep="last").set_index("timestamp").price_excl_vat.sort_index()
    s=s[s.index<now]
    grouped=s.resample("1h").agg(["mean","count"])
    actual=grouped["mean"].where(grouped["count"]==4)
    daily=local_daily(raw,now)
    return actual,daily


def price_context(actual,daily):
    """Shift all averages by one local date. DST hour profiles pool duplicates."""
    daily=daily.asfreq("D")
    origin=pd.date_range(daily.index.min(),daily.index.max()+pd.Timedelta(days=1),freq="D")
    d=daily.reindex(origin)
    ctx=pd.DataFrame(index=origin)
    for n in (1,3,7,14,30,90):
        ctx[f"recent{n}"]=d.shift(1).rolling(n,min_periods=max(1,int(n*.8))).mean()
    ctx["std30"]=d.shift(1).rolling(30,min_periods=24).std()
    ctx.index.name="origin"
    loc=actual.index.tz_convert(TZ)
    hp=pd.DataFrame({"date":loc.tz_localize(None).normalize(),"hour":loc.hour,"price":actual.to_numpy()})
    hp=hp.pivot_table(index="date",columns="hour",values="price",aggfunc="mean").reindex(index=origin,columns=range(24))
    # Profile lookup always for prior local dates, never the target day.
    profiles=[]
    for n in (1,3,7,28):
        x=hp.shift(1).rolling(n,min_periods=max(1,int(n*.7))).mean()
        x.index.name="origin";x.columns.name="hour"
        profiles.append(x.stack(future_stack=True).rename(f"hour_mean{n}"))
    hour_context=pd.concat(profiles,axis=1).reset_index()
    # Centered 31-day averages are safe only when looked up one year before target.
    # The latest contributing date is at least 335 days before the origin.
    seasonal=d.rolling(31,center=True,min_periods=20).mean()
    return ctx.reset_index(),hour_context,seasonal


def fi_holiday(x):
    d=x.date();e=easter(d.year)
    fixed={(1,1),(1,6),(5,1),(12,6),(12,24),(12,25),(12,26)}
    return int((d.month,d.day) in fixed or (d-e).days in (-2,0,1,39,49)
               or (d.month==6 and 19<=d.day<=26 and d.weekday() in (4,5))
               or (d.weekday()==5 and ((d.month==10 and d.day>=31) or (d.month==11 and d.day<=6))))


def calendar_context(frame,target_dates,ctx,seasonal):
    frame=frame.copy();frame["date"]=pd.to_datetime(target_dates)
    if (frame.date<=frame.origin).any():
        raise ValueError("Target must be after forecast origin")
    frame=frame.merge(ctx,on="origin",how="left",validate="many_to_one")
    past=frame.date-pd.DateOffset(years=1)
    if ((past+pd.Timedelta(days=15))>=frame.origin).any():
        raise ValueError("Seasonal look-ahead")
    frame["seasonal"]=seasonal.reindex(past).to_numpy()
    frame["seasonal"]=frame.seasonal.fillna(frame.recent30)
    frame["blend"]=.5*(frame.recent30+frame.seasonal)
    frame["weekday"]=frame.date.dt.dayofweek
    frame["weekend"]=(frame.weekday>=5).astype(int)
    holiday_map={d:fi_holiday(d) for d in frame.date.unique()}
    frame["holiday"]=frame.date.map(holiday_map)
    doy=frame.date.dt.dayofyear
    frame["season_sin"]=np.sin(2*np.pi*doy/365.25);frame["season_cos"]=np.cos(2*np.pi*doy/365.25)
    return frame


def weather_days(weather):
    w=weather.copy()
    w["date"]=w.target.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    keys=["origin","date","lead","exact_run"]
    g=w.groupby(keys,sort=False)
    days=g[WEATHER].mean().rename(columns={k:"day_"+k for k in WEATHER})
    days["day_wind_variation"]=g.wind_proxy.std()
    days["day_min_temp"]=g.temp.min();days["day_max_temp"]=g.temp.max()
    days["hours"]=g.size()
    days=days.reset_index()
    local=days.date.dt.tz_localize(TZ)
    expected=(local+pd.DateOffset(days=1)-local).dt.total_seconds()/3600
    return days[days.hours==expected].drop(columns="hours")


def frames(weather,actual,daily,latest_only=False):
    ctx,hour_ctx,seasonal=price_context(actual,daily)
    weather=weather.copy()
    weather["date"]=weather.target.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    wd=weather_days(weather)
    short=weather[weather.lead<=5].merge(wd,on=["origin","date","lead","exact_run"],how="inner",validate="many_to_one")
    short["hour"]=short.target.dt.tz_convert(TZ).dt.hour
    short["hour_sin"]=np.sin(2*np.pi*short.hour/24);short["hour_cos"]=np.cos(2*np.pi*short.hour/24)
    short=calendar_context(short,short.date,ctx,seasonal).merge(hour_ctx,on=["origin","hour"],how="left",validate="many_to_one")
    short["actual"]=actual.reindex(short.target).to_numpy()
    short["price_baseline"]=short.hour_mean7.fillna(short.recent7)
    # Older archive day 6 adds winter history for long model. Exact 6–14 runs
    # cover the true test/live horizons. Never construct imaginary older day 14 runs.
    long=wd[wd.lead>=6].copy()
    long=calendar_context(long,long.date,ctx,seasonal)
    long["actual"]=daily.reindex(long.date).to_numpy()
    long["price_baseline"]=long.blend
    return short.sort_values(["origin","target"]),long.sort_values(["origin","date"])


def load_weather(cache=CACHE,prior=True):
    exact=[]
    for p in sorted(Path(cache).glob("????-??-??.csv.gz")):
        origin=p.name[:10]
        d=read_cached(p,origin);d["origin"]=pd.Timestamp(origin);d["exact_run"]=1
        exact.append(d)
    if not exact:raise ValueError("No exact GFS runs")
    data=pd.concat(exact,ignore_index=True)
    if prior:
        old=load_prior(cache=Path(cache)/"prior")
        data=pd.concat([old,data],ignore_index=True)
    return data


def model_weights(df):
    # Older conservative archive is useful, but exact operational forecasts
    # receive more weight. 18-month half-life adapts to recent market conditions.
    age=(df.origin.max()-df.origin).dt.days.to_numpy()
    return np.power(.5,age/540)*np.where(df.exact_run==1,1.0,.65)


def fit(df,features,loss):
    size=24 if "hour_sin" in features else 12
    model=HistGradientBoostingRegressor(loss=loss,max_iter=150,learning_rate=.055,
        max_leaf_nodes=size,min_samples_leaf=65 if size==24 else 32,
        l2_regularization=4,random_state=42,early_stopping=False)
    if len(df)<500:raise ValueError("Too little training data")
    model.fit(df[features],df.actual,sample_weight=model_weights(df))
    return model


def split(df,as_of):
    # Exact runs only for validation and latest test; targets of each training
    # set must settle before the next simulated forecast origin.
    first_test=as_of-pd.Timedelta(days=70)
    first_val=first_test-pd.Timedelta(days=60)
    training=df[df.date<first_val]
    validation=df[(df.exact_run==1)&(df.origin>=first_val)&(df.date<first_test)]
    training_final=df[df.date<first_test]
    test=df[(df.exact_run==1)&(df.origin>=first_test)&(df.date<as_of)]
    if training.origin.nunique()<100 or validation.origin.nunique()<30 or test.origin.nunique()<35:
        raise ValueError("Insufficient independent historical origin dates")
    return training,validation,training_final,test,first_val,first_test


def measure(df,p):
    return unit_scores(scores(df.actual,p))


def v2_pairs(df,p,reference=REFERENCE):
    """Match actual V2 out-of-sample predictions on target timestamp and lead."""
    ref=[]
    for lead in range(1,6):
        path=Path(reference)/f"test_predictions_v2_day{lead}.csv"
        d=pd.read_csv(path,usecols=["timestamp","predicted"])
        d["target"]=pd.to_datetime(d.timestamp,utc=True);d["lead"]=lead
        ref.append(d[["target","lead","predicted"]].rename(columns={"predicted":"v2"}))
    return df[["target","lead","origin","date","actual"]].assign(candidate=np.asarray(p)).merge(
        pd.concat(ref,ignore_index=True),on=["target","lead"],how="inner",validate="one_to_one")


def v2_comparison(df,p,reference=REFERENCE):
    paired=v2_pairs(df,p,reference)
    if len(paired)<500: return {"note":"Insufficient overlap with the original V2 historical test","n":len(paired)}
    report={"description":V2_LABEL,"n":len(paired),"distinct_target_days":paired.date.nunique(),
        "candidate":measure(paired,paired.candidate),"v2":measure(paired,paired.v2),
        "by_lead":[]}
    for l,g in paired.groupby("lead"):
        report["by_lead"].append({"lead":int(l),"candidate":measure(g,g.candidate),"v2":measure(g,g.v2)})
    report["improvement_pct"]=round(100*(1-report["candidate"]["mae"]/report["v2"]["mae"]),2)
    return report


def select_blend(validation,validation_pred,test,test_pred):
    """Exploratory V2 blend. Tune weights only on earlier validation overlap."""
    val=v2_pairs(validation,validation_pred);te=v2_pairs(test,test_pred)
    weights={};by=[]
    for lead in range(1,6):
        v=val[val.lead==lead]
        if v.date.nunique()<20:
            weights[lead]=0.;continue
        base=measure(v,v.v2)
        candidates=[]
        for w in (.15,.30,.45,.60,.75,1.):
            m=measure(v,(1-w)*v.v2+w*v.candidate)
            if m["mae"]<=.98*base["mae"] and m["rmse"]<=base["rmse"]:
                candidates.append((m["mae"],w))
        weights[lead]=min(candidates)[1] if candidates else 0.
    if te.empty:return {"weights":weights,"n":0,"note":"No paired historical test"}
    te=te.copy();w=te.lead.map(weights);te["blend"]=(1-w)*te.v2+w*te.candidate
    for lead,g in te.groupby("lead"):
        by.append({"lead":int(lead),"weather_weight":weights[int(lead)],"blend":measure(g,g.blend),"v2":measure(g,g.v2)})
    base=measure(te,te.v2);candidate=measure(te,te.blend)
    return {"weights":weights,"n":len(te),"validation_days":int(val.date.nunique()),
        "distinct_target_days":int(te.date.nunique()),"v2":base,"blend":candidate,"by_lead":by,
        "improvement_pct":round(100*(1-candidate["mae"]/base["mae"]),2),
        "historical_gate_passed":te.date.nunique()>=35 and improvement_gate(base,candidate),
        "note":"Exploratory blend after first challenger test; requires prospective validation. Weights selected using earlier validation only."}

def improvement_gate(base,candidate):
    # Predeclared conservative historical gate; prospective evaluation is
    # required separately. Neither automatic training nor this gate promotes V2.
    return candidate["mae"]<=.97*base["mae"] and candidate["rmse"]<=base["rmse"]


def evaluate_and_fit(df,features,price_features,issue,hourly):
    data=df.dropna(subset=["actual","recent7","recent30","price_baseline"]).copy()
    tr,val,tf,te,first_val,first_test=split(data,issue)
    validation={}
    for loss in ("absolute_error","squared_error"):
        m=fit(tr,features,loss);validation[loss]=measure(val,m.predict(val[features]))
    selected=min(validation,key=lambda x:validation[x]["mae"])
    candidate=fit(tf,features,selected)
    price_only=fit(tf,price_features,selected)
    pred=candidate.predict(te[features]);price_pred=price_only.predict(te[price_features])
    report={"kind":"hourly" if hourly else "daily_6_14",
        "selection":selected,"validation":validation,
        "test_origin_start":str(first_test.date()),"test_origin_end":str(te.origin.max().date()),
        "distinct_test_origins":int(te.origin.nunique()),"distinct_test_target_days":int(te.date.nunique()),
        "training_origins":int(tf.origin.nunique()),"training_rows":len(tf),
        "exact_training_rows":int(tf.exact_run.sum()),
        "weather_model":measure(te,pred),"price_only_model":measure(te,price_pred),
        "simple_baseline":measure(te,te.price_baseline),"by_lead":[]}
    te=te.copy();te["residual"]=te.actual-pred
    for lead,g in te.assign(candidate=pred,price_only=price_pred).groupby("lead"):
        report["by_lead"].append({"lead":int(lead),"weather":measure(g,g.candidate),
            "price_only":measure(g,g.price_only),"baseline":measure(g,g.price_baseline)})
    report["historical_gate_vs_price_only"]=improvement_gate(report["price_only_model"],report["weather_model"])
    if hourly:
        report["v2_paired"]=v2_comparison(te,pred)
        val_model=fit(tr,features,selected)
        report["exploratory_v2_blend"]=select_blend(val,val_model.predict(val[features]),te,pred)
        p=report["v2_paired"]
        report["historical_gate_vs_current"]=p.get("distinct_target_days",0)>=35 and improvement_gate(p["v2"],p["candidate"])
    else:
        report["historical_gate_vs_current"]=improvement_gate(report["simple_baseline"],report["weather_model"])
    report["historical_gate_passed"]=report["historical_gate_vs_current"] and report["historical_gate_vs_price_only"]
    # Refit with all settled target prices only AFTER calculating test metrics.
    full=data[data.date<issue]
    live=fit(full,features,selected)
    report["latest_training_target"]=str(full.date.max().date())
    report["live_training_origins"]=int(full.origin.nunique())
    return live,te,report


def live_rows(df,features,model,test,hourly,issue):
    df=df[df.origin==issue].copy()
    if hourly:
        expected=len(pd.date_range(pd.Timestamp(issue).tz_localize(TZ)+pd.DateOffset(days=1),
            pd.Timestamp(issue).tz_localize(TZ)+pd.DateOffset(days=6),freq="h",inclusive="left"))
        if len(df)!=expected:raise ValueError(f"Incomplete future hourly rows: {len(df)} / {expected}")
    elif len(df)!=9 or list(df.lead)!=list(range(6,15)):
        raise ValueError("Incomplete 6–14 day estimate")
    p=model.predict(df[features])
    rows=[]
    for (_,r),pred in zip(df.iterrows(),p):
        res=test.loc[test.lead==r.lead,"residual"]
        lo,hi=res.quantile([.1,.9])
        if not np.isfinite([pred,lo,hi]).all() or len(res)<30:raise ValueError("Invalid prediction")
        row={"lead":int(r.lead),"price":round(float(pred*VAT),3),
             "lower":round(float((pred+lo)*VAT),3),"upper":round(float((pred+hi)*VAT),3)}
        row["start" if hourly else "date"]=r.target.isoformat() if hourly else str(r.date.date())
        if hourly:row["end"]=(r.target+pd.Timedelta(hours=1)).isoformat()
        rows.append(row)
    return rows


def save_json(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8");tmp.replace(path)


def load_prices(path,now,refresh):
    raw=pd.read_csv(path)
    if refresh:
        from collect_prices import fetch_prices
        recent=fetch_prices((now-pd.Timedelta(days=8)).to_pydatetime(),now.floor("h").to_pydatetime())
        new=pd.DataFrame([{"startTime":r["date"],"price_excl_vat":r["value"]} for r in recent])
        raw=pd.concat([raw,new],ignore_index=True)
    return raw


def run(history,cache,output,refresh=True,as_of=None):
    now=pd.Timestamp(as_of) if as_of else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:raise ValueError("Timezone required")
    now=now.tz_convert("UTC")
    issue=pd.Timestamp(latest_issue(now))
    if issue.date()!=now.tz_convert(TZ).date():
        raise ValueError("Run must execute after 08 UTC and before midnight in Finland")
    raw=load_prices(history,now,refresh)
    actual,daily=prior_prices(raw,now)
    # Complete data for yesterday is required. Any future data in file is not
    # allowed to contribute to training or features at origin.
    latest=daily.loc[:issue-pd.Timedelta(days=1)].last_valid_index()
    if latest is None or (issue-latest).days>2:raise ValueError("Missing recent Finnish daily prices")
    weather=load_weather(cache)
    weather=weather[weather.origin<=issue]
    hourly,long=frames(weather,actual,daily)
    weather_features=HOURLY_FEATURES
    hourly_price=CONTEXT+CALENDAR+HOUR
    daily_price=CONTEXT+CALENDAR
    print("Hourly frames",len(hourly),"Daily frames",len(long),"Exact origins",weather[weather.exact_run==1].origin.nunique(),flush=True)
    hm,ht,hr=evaluate_and_fit(hourly,weather_features,hourly_price,issue,True)
    print("Hourly test",json.dumps(hr),flush=True)
    dm,dt,dr=evaluate_and_fit(long,DAILY_FEATURES,daily_price,issue,False)
    print("Daily test",json.dumps(dr),flush=True)
    h=live_rows(hourly,weather_features,hm,ht,True,issue)
    d=live_rows(long,DAILY_FEATURES,dm,dt,False,issue)
    generated=now if as_of else pd.Timestamp.now(tz="UTC")
    out={"updated":generated.isoformat(),"origin":str(issue.date()),"gfs_run":issue.strftime("%Y-%m-%dT00:00:00Z"),
         "predictors_available_by":issue.strftime("%Y-%m-%dT08:00:00Z"),
         "model":"experimental_weather_challenger","country":"FI","unit":"snt/kWh","vat_included":True,
         "status":"shadow_only","price_data_through":str(latest.date()),
         "exact_weather_origins":int(weather[weather.exact_run==1].origin.nunique()),
         "hourly":h,"days":d,"hourly_test":hr,"daily_test":dr,
         "note":"Prospective comparison is required before replacing production. Historical residual intervals are not coverage guarantees.",
         "source":"Open-Meteo GFS exact runs; earlier conservative previous-run forecasts used only for training"}
    save_json(output,out)
    print("Wrote",output,flush=True)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--history",default="history/prices.csv")
    p.add_argument("--cache",default=str(CACHE))
    p.add_argument("--output",default="docs/forecast-weather-challenger.json")
    p.add_argument("--as-of")
    p.add_argument("--no-refresh",action="store_true")
    args=p.parse_args()
    run(Path(args.history),Path(args.cache),Path(args.output),not args.no_refresh,args.as_of)
