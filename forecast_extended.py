"""Experimental daily (6–14 days) and monthly (six full months) price outlook.

Only use information available at the forecast origin. Test on later dates than
model selection. Values are daily/monthly spot averages, not hourly predictions.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

TZ = "Europe/Helsinki"
VAT = 1.255
LEADS = range(6, 15)
OUTPUT = Path("docs/forecast-extended.json")


def local_daily(raw, before):
    """Build complete Finnish calendar day means from quarter-hour observations."""
    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["startTime"], utc=True, format="mixed")
    raw["price_excl_vat"] = pd.to_numeric(raw["price_excl_vat"], errors="coerce")
    s = raw.drop_duplicates("timestamp", keep="last").set_index("timestamp")["price_excl_vat"].sort_index()
    s = s.loc[s.index < before]
    # Historical collection explicitly uses quarter granularity, including older hourly prices.
    hourly = s.resample("1h").agg(["mean", "count"])
    actual = hourly["mean"].where(hourly["count"] == 4)
    local = actual.tz_convert(TZ)
    stats = local.resample("D").agg(["mean", "count"])
    # The next local midnight can be 23/24/25 elapsed hours away.
    expected = [(t + pd.DateOffset(days=1) - t).total_seconds() / 3600 for t in stats.index]
    daily = stats["mean"].where(stats["count"] == np.array(expected))
    daily.index = daily.index.tz_localize(None)
    return daily.astype(float).asfreq("D")


def daily_features(daily, origins):
    d = daily.asfreq("D")
    records = []
    for origin in pd.DatetimeIndex(origins):
        known = d.loc[:origin-pd.Timedelta(days=1)]
        if known.dropna().empty:
            continue
        last = known.last_valid_index()
        gap = (origin-last).days
        if gap > 3 or len(known) < 60:
            continue
        recent = {f"mean{n}": known.tail(n).mean() for n in (1,3,7,14,30,60,90,365)}
        recent["std30"] = known.tail(30).std()
        recent["gap"] = gap
        # Both seasonal averages use only dates strictly before origin.
        for lead in LEADS:
            target = origin + pd.Timedelta(days=lead)
            seasonal_date = target-pd.DateOffset(years=1)
            seasonal_window = known.loc[seasonal_date-pd.Timedelta(days=15):seasonal_date+pd.Timedelta(days=15)]
            previous_year = seasonal_window.mean()
            last_year = known.loc[origin-pd.DateOffset(years=1)-pd.Timedelta(days=30):origin-pd.DateOffset(years=1)-pd.Timedelta(days=1)].mean()
            recent7=recent["mean7"]
            recent30=recent["mean30"]
            # Fallbacks before sufficient seasonal history.
            prior_year = previous_year if pd.notna(previous_year) else recent30
            records.append({
                "origin":origin, "target":target, "lead":lead,
                **recent, "seasonal":prior_year, "year_delta":recent30-last_year,
                "weekday":target.weekday(), "weekend":int(target.weekday()>=5),
                "season_sin":np.sin(2*np.pi*target.dayofyear/365.25),
                "season_cos":np.cos(2*np.pi*target.dayofyear/365.25),
                "actual":d.get(target,np.nan),
                "recent7":recent7,
                "recent30":recent30,
                "seasonal30":prior_year,
                "blend":.5*recent30+.5*prior_year,
            })
    return pd.DataFrame(records)


FEATURES = ["lead","mean1","mean3","mean7","mean14","mean30","mean60","mean90","mean365",
            "std30","gap","seasonal","year_delta","weekday","weekend","season_sin","season_cos"]
BASELINES = ["recent7","recent30","seasonal30","blend"]


def fit_daily(df):
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=110, learning_rate=.055,
        max_leaf_nodes=12, min_samples_leaf=50, l2_regularization=3,
        random_state=42, early_stopping=False,
    )
    model.fit(df[FEATURES],df.actual)
    return model


def scores(actual,predicted):
    e=np.asarray(predicted)-np.asarray(actual)
    return {"mae":float(np.abs(e).mean()),"rmse":float(np.sqrt(np.mean(e**2))),
            "bias":float(e.mean()),"n":len(e)}


def unit_scores(s):
    return {k:round(v*VAT,3) if k!="n" else v for k,v in s.items()}


def predict_daily(method,model,df):
    if method=="gradient_boosting":
        return model.predict(df[FEATURES])
    return df[method].to_numpy()


def daily_outlook(daily,issue):
    hist=daily.loc[:issue-pd.Timedelta(days=1)]
    end=hist.last_valid_index()
    if end is None or (issue-end).days>3:
        raise ValueError("Recent daily electricity prices missing")
    origins=pd.date_range(hist.index.min()+pd.Timedelta(days=90),end-pd.Timedelta(days=14),freq="D")
    frame=daily_features(hist,origins).dropna(subset=["actual","recent7","recent30","seasonal30","blend"])
    test_start=end-pd.Timedelta(days=180)
    val_start=test_start-pd.Timedelta(days=180)
    train=frame[frame.target<val_start]
    validation=frame[(frame.origin>=val_start)&(frame.target<test_start)]
    test=frame[(frame.origin>=test_start)&(frame.target<=end)]
    if min(len(train),len(validation),len(test))<500:
        raise ValueError("Insufficient independent daily price history")
    model=fit_daily(train)
    candidates=BASELINES+["gradient_boosting"]
    val_metrics={m:scores(validation.actual,predict_daily(m,model,validation)) for m in candidates}
    selected=min(candidates,key=lambda m:val_metrics[m]["mae"])
    # Untouched test period; all training targets precede first test origin.
    train_final=frame[frame.target<test_start]
    model=fit_daily(train_final)
    test_metrics={m:scores(test.actual,predict_daily(m,model,test)) for m in candidates}
    selected_test=test_metrics[selected]
    # Conservative guard: don't promote a complex challenger that failed the
    # untouched test against the best validation-selected simple baseline.
    baseline=min(BASELINES,key=lambda m:val_metrics[m]["mae"])
    if selected=="gradient_boosting" and (
        selected_test["mae"]>=test_metrics[baseline]["mae"] or
        selected_test["rmse"]>test_metrics[baseline]["rmse"]
    ):
        selected=baseline
    final_model=fit_daily(frame)
    future=daily_features(hist,[issue])
    if len(future)!=len(LEADS):
        raise ValueError("Incomplete daily input")
    prediction=predict_daily(selected,final_model,future)
    test=test.copy();test["residual"]=test.actual-predict_daily(selected,model,test)
    rows=[]
    for (_,r),p in zip(future.iterrows(),prediction):
        residual=test.loc[test.lead==r.lead,"residual"]
        q10,q90=residual.quantile([.1,.9])
        rows.append({"date":str(r.target.date()),"lead":int(r.lead),
                     "price":round(float(p*VAT),3),"lower":round(float((p+q10)*VAT),3),
                     "upper":round(float((p+q90)*VAT),3)})
    info={"method":selected,"validation_start":str(val_start.date()),
          "test_start":str(test_start.date()),"test_end":str(end.date()),
          "validation_selection":{m:unit_scores(s) for m,s in val_metrics.items()},
          "test_metrics":{m:unit_scores(s) for m,s in test_metrics.items()},
          "mae":unit_scores(test_metrics[selected])["mae"],"rmse":unit_scores(test_metrics[selected])["rmse"],
          "distinct_test_days":int(test.target.nunique()),"n":len(test),
          "error_interval":"historical residual 10th–90th percentile per lead, not a coverage guarantee"}
    return rows,info


def complete_months(daily):
    monthly=daily.resample("MS").agg(["mean","count"])
    return monthly["mean"].where(monthly["count"]==monthly.index.days_in_month).dropna()


def month_features(monthly,origin):
    # At origin, only preceding fully completed calendar months are available.
    known=monthly.loc[monthly.index<origin]
    if len(known)<12:
        return []
    last3=known.tail(3).mean()
    last12=known.tail(12).mean()
    records=[]
    for lead in range(1,7):
        target=origin+pd.DateOffset(months=lead)
        seasonal=known.loc[known.index.month==target.month]
        season=seasonal.tail(3).mean() if len(seasonal) else last12
        prev=known.get(target-pd.DateOffset(years=1),season)
        records.append({"origin":origin,"target":target,"lead":lead,
                        "actual":monthly.get(target,np.nan),"recent3":last3,
                        "annual":last12,"seasonal":season,"lastyear":prev,
                        "blend":.55*season+.45*last12,
                        "recent_blend":.4*season+.3*last12+.3*last3})
    return records


def monthly_outlook(daily,issue):
    monthly=complete_months(daily.loc[:issue-pd.Timedelta(days=1)])
    origin=issue.replace(day=1)
    records=[]
    for o in pd.date_range(monthly.index.min()+pd.DateOffset(months=12),origin-pd.DateOffset(months=1),freq="MS"):
        records.extend(month_features(monthly,o))
    frame=pd.DataFrame(records).dropna(subset=["actual"])
    # Calendar-year 2026 (or the latest twelve complete months) is untouched test.
    test_start=monthly.index.max()-pd.DateOffset(months=11)
    validation=frame[frame.target<test_start]
    test=frame[frame.target>=test_start]
    if validation.target.nunique()<6 or test.target.nunique()<6:
        raise ValueError("Insufficient independent months for long-horizon test")
    candidates=["recent3","annual","seasonal","lastyear","blend","recent_blend"]
    val_metrics={m:scores(validation.actual,validation[m]) for m in candidates}
    selected=min(candidates,key=lambda m:val_metrics[m]["mae"])
    test_metrics={m:scores(test.actual,test[m]) for m in candidates}
    future=month_features(monthly,origin)
    rows=[]
    for r in future:
        p=r[selected]
        # Sparse and correlated monthly residuals: pool adjacent lead groups.
        grp=test[test.lead<=3] if r["lead"]<=3 else test[test.lead>3]
        residual=grp.actual-grp[selected]
        q10,q90=residual.quantile([.1,.9])
        rows.append({"month":r["target"].strftime("%Y-%m"),"lead":r["lead"],
                     "price":round(float(p*VAT),3),
                     "seasonal_price":round(float(r["seasonal"]*VAT),3),
                     "lower":round(float((p+q10)*VAT),3),
                     "upper":round(float((p+q90)*VAT),3)})
    info={"method":selected,"test_start":str(test_start.date()),"test_end":str(monthly.index.max().date()),
          "validation_selection":{m:unit_scores(s) for m,s in val_metrics.items()},
          "test_metrics":{m:unit_scores(s) for m,s in test_metrics.items()},
          "mae":unit_scores(test_metrics[selected])["mae"],"rmse":unit_scores(test_metrics[selected])["rmse"],
          "distinct_test_months":int(test.target.nunique()),"n":len(test),
          "error_interval":"historical monthly residuals pooled by lead, very limited independent months"}
    return rows,info


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--history",default="history/prices.csv")
    parser.add_argument("--as-of")
    parser.add_argument("--output",default=str(OUTPUT))
    parser.add_argument("--no-refresh",action="store_true")
    args=parser.parse_args()
    now=pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None: raise ValueError("Origin must have an explicit timezone")
    now=now.tz_convert("UTC")
    issue=now.tz_convert(TZ).normalize().tz_localize(None)
    raw=pd.read_csv(args.history)
    if not args.no_refresh:
        from collect_prices import fetch_prices
        recent=fetch_prices((now-pd.Timedelta(days=7)).to_pydatetime(),now.floor("h").to_pydatetime())
        latest=pd.DataFrame([{"startTime":r["date"],"price_excl_vat":r["value"]} for r in recent])
        raw=pd.concat([raw,latest],ignore_index=True)
    daily=local_daily(raw,now.floor("h"))
    days,day_info=daily_outlook(daily,issue)
    months,month_info=monthly_outlook(daily,issue)
    out={"updated":now.isoformat(),"origin":str(issue.date()),"country":"FI","unit":"snt/kWh",
         "vat_included":True,"model":"experimental_extended_v1",
         "days":days,"months":months,"daily_test":day_info,"monthly_test":month_info,
         "data_through":str(daily.loc[:issue-pd.Timedelta(days=1)].last_valid_index().date()),
         "inputs":"historical electricity prices and calendar only; no long-range weather/futures inputs"}
    assert len(days)==9 and len(months)==6
    for r in days+months:
        assert np.isfinite([r["price"],r["lower"],r["upper"]]).all() and r["lower"]<=r["upper"]
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp");temp.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8");temp.replace(path)
    print("Daily:",json.dumps(day_info,ensure_ascii=False));print("Monthly:",json.dumps(month_info,ensure_ascii=False))
    print("Wrote",path)


if __name__=="__main__":
    main()
