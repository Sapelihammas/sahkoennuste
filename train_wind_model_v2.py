from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

out = Path("models/wind_v2")
out.mkdir(parents=True, exist_ok=True)
g = pd.read_csv("history/fingrid.csv")
g["timestamp"] = pd.to_datetime(g.timestamp, utc=True, format="mixed")
y = g.drop_duplicates("timestamp").set_index("timestamp").wind.sort_index().resample("1h").mean()
w = pd.read_csv("history/weather_forecasts.csv")
tc = next(c for c in ["timestamp","startTime","time"] if c in w)
w["timestamp"] = pd.to_datetime(w[tc], utc=True, format="mixed")
cols = [c for c in w.select_dtypes("number") if "_previous_day" in c]
w = w.pivot_table(index="timestamp", columns="city", values=cols)
w.columns = [f"{v}_{city}" for v,city in w.columns]
w = w.sort_index().resample("1h").mean()
idx = y.index.intersection(w.index)
end = idx.max()
cutoff = end - pd.Timedelta(days=90)
results = []
for day in range(1,6):
    cols = [c for c in w if f"_previous_day{day}_" in c]
    if not cols:
        raise ValueError(f"No weather for day {day}")
    X = w.loc[idx,cols].copy()
    X.columns = [c.replace(f"_previous_day{day}_","_forecast_") for c in cols]
    X["month_sin"] = np.sin(2*np.pi*idx.month/12)
    X["month_cos"] = np.cos(2*np.pi*idx.month/12)
    X["trend_days"] = (idx - pd.Timestamp("2023-01-01",tz="UTC")).total_seconds()/86400
    target = y.reindex(idx)
    baseline = y.shift(168).reindex(idx)
    valid = target.notna() & baseline.notna() & X.iloc[:,:len(cols)].notna().all(axis=1)
    train = valid & (idx < cutoff - pd.Timedelta(days=6))
    test = valid & (idx >= cutoff)
    assert train.sum() >= 1000 and test.sum() >= 500
    # Estimate recent production scale using only observations older than the forecast horizon.
    scale = y.shift(168).rolling(24*90,min_periods=24*30).quantile(.95).reindex(idx)
    valid = valid & scale.notna() & (scale > 0)
    train = valid & (idx < cutoff - pd.Timedelta(days=6))
    test = valid & (idx >= cutoff)
    X["recent_scale_mw"] = scale
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.base import clone
    candidates = [
        ("raw_xgb", XGBRegressor(n_estimators=500,max_depth=5,learning_rate=.04,n_jobs=2,random_state=42),False),
        ("scaled_xgb", XGBRegressor(n_estimators=700,max_depth=4,learning_rate=.035,n_jobs=2,random_state=42),True),
        ("scaled_hist", HistGradientBoostingRegressor(max_iter=350,max_leaf_nodes=31,l2_regularization=1,random_state=42),True),
    ]
    scores = []
    for name, estimator, normalized in candidates:
        errors = []
        for days in (120,60):
            boundary = cutoff - pd.Timedelta(days=days)
            fit = train & (idx < boundary-pd.Timedelta(days=6))
            val = train & (idx >= boundary) & (idx < boundary+pd.Timedelta(days=45))
            if fit.sum()<1000 or val.sum()<500:
                raise ValueError("Insufficient validation history")
            m = clone(estimator)
            m.fit(X.loc[fit],(target/scale if normalized else target).loc[fit])
            p = m.predict(X.loc[val]) * (scale.loc[val] if normalized else 1)
            errors.append(mean_absolute_error(target.loc[val],np.maximum(0,p)))
        scores.append(np.mean(errors))
    name, model, normalized = candidates[int(np.argmin(scores))]
    print("Day",day,"validation scores",dict(zip([c[0] for c in candidates],scores)),"selected",name)
    model.fit(X.loc[train],(target/scale if normalized else target).loc[train])
    pred = np.maximum(0,model.predict(X.loc[test]) * (scale.loc[test] if normalized else 1))
    actual = target.loc[test]
    mae = mean_absolute_error(actual,pred)
    base = mean_absolute_error(actual,baseline.loc[test])
    results.append(dict(day=day,mae_mw=mae,rmse_mw=np.sqrt(mean_squared_error(actual,pred)),baseline_mae_mw=base,bias_mw=float(np.mean(pred-actual)),n=int(test.sum())))
    pd.DataFrame({"actual_mw":actual,"predicted_mw":pred,"baseline_mw":baseline.loc[test]}).to_csv(out/f"test_day{day}.csv")
    model.fit(X.loc[valid],(target/scale if normalized else target).loc[valid])
    joblib.dump({"model":model,"features":list(X.columns),"day":day,"normalized":normalized,"scale_definition":"lag168 rolling90d q95"},out/f"day{day}.joblib")
summary = pd.DataFrame(results)
summary.to_csv(out/"metrics.csv",index=False)
print(summary.to_string(index=False))
