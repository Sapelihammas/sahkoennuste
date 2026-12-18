from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

out = Path("models/wind_spatial")
out.mkdir(parents=True, exist_ok=True)
g = pd.read_csv("history/fingrid.csv")
g["timestamp"] = pd.to_datetime(g.timestamp, utc=True, format="mixed")
y = g.drop_duplicates("timestamp").set_index("timestamp").wind.sort_index().resample("1h").mean()
w = pd.read_csv("history/regional_weather_history.csv")
tc = next(c for c in ["timestamp","startTime","time"] if c in w)
w["timestamp"] = pd.to_datetime(w[tc], utc=True, format="mixed")
cols = [c for c in w.select_dtypes("number") if "_previous_day" in c]
w = w.pivot_table(index="timestamp", columns="city", values=cols)
w.columns = [f"{v}_{city}" for v,city in w.columns]
w = w.sort_index().resample("1h").mean()
idx = y.index.intersection(w.index)
end = idx.max()
cutoff = end - pd.Timedelta(days=90)
cap=pd.read_csv("history/wind_capacity.csv")
cap["timestamp"]=pd.to_datetime(cap.timestamp,utc=True)
cap=cap.set_index("timestamp").capacity_mw.sort_index()
# Conservative availability proxy: capacity observations delayed by 14 days.
# Historical publication vintages are not available in this archive.
cap.index=cap.index+pd.Timedelta(days=14)
weights=pd.read_csv("wind_join/annual_spatial_weights.csv")
weights=weights.pivot(index="year",columns="city",values="share").fillna(0)
results = []
for day in range(1,6):
    cols = [c for c in w if f"_previous_day{day}_" in c]
    if not cols:
        raise ValueError(f"No weather for day {day}")
    X = w.loc[idx,cols].copy()
    X.columns = [c.replace(f"_previous_day{day}_","_forecast_") for c in cols]
    # Cubic wind proxy, capped to avoid extrapolating above rated speed.
    speed = X[[c for c in X if c.startswith("wind_speed_100m_")]]
    if speed.shape[1] != 30:
        raise ValueError("Expected 30 regional wind speed features")
    X["wind_proxy_mean"] = speed.clip(lower=0,upper=12).pow(3).mean(axis=1)
    X["wind_speed_mean"] = speed.mean(axis=1)
    X["wind_speed_std"] = speed.std(axis=1)
    # Use year of conservative forecast origin, not target year.
    years=(idx-pd.Timedelta(days=day+1)).year
    names=[c.removeprefix("wind_speed_100m_forecast_") for c in speed]
    weight=weights.reindex(index=years,columns=names).fillna(0).to_numpy()
    assert np.allclose(weight.sum(axis=1),1)
    v=speed.to_numpy()
    X["weighted_cubic"]=np.sum(weight*np.clip(v,0,12)**3,axis=1)
    X["weighted_speed"]=np.sum(weight*v,axis=1)
    X["weighted_spread"]=np.sqrt(np.sum(weight*(v-X["weighted_speed"].to_numpy()[:,None])**2,axis=1))
    X["month_sin"] = np.sin(2*np.pi*idx.month/12)
    X["month_cos"] = np.cos(2*np.pi*idx.month/12)
    X["trend_days"] = (idx - pd.Timestamp("2023-01-01",tz="UTC")).total_seconds()/86400
    target = y.reindex(idx)
    available=cap.reindex(idx-pd.Timedelta(days=day+1),method="ffill")
    available.index=idx
    valid_capacity=available.notna() & (available>0)
    factor=target/available
    baseline = y.shift(168).reindex(idx)
    valid = valid_capacity & target.notna() & baseline.notna() & X.notna().all(axis=1)
    train = valid & (idx < cutoff - pd.Timedelta(days=6))
    test = valid & (idx >= cutoff)
    assert train.sum() >= 1000 and test.sum() >= 500
    model = XGBRegressor(n_estimators=500,max_depth=5,learning_rate=.04,n_jobs=2,random_state=42)
    model.fit(X.loc[train],factor.loc[train])
    pred = np.maximum(0,model.predict(X.loc[test])) * available.loc[test].to_numpy()
    actual = target.loc[test]
    mae = mean_absolute_error(actual,pred)
    base = mean_absolute_error(actual,baseline.loc[test])
    results.append(dict(day=day,mae_mw=mae,rmse_mw=np.sqrt(mean_squared_error(actual,pred)),baseline_mae_mw=base,bias_mw=float(np.mean(pred-actual)),n=int(test.sum())))
    pd.DataFrame({"actual_mw":actual,"predicted_mw":pred,"baseline_mw":baseline.loc[test]}).to_csv(out/f"test_day{day}.csv")
    model.fit(X.loc[valid],factor.loc[valid])
    joblib.dump({"model":model,"features":list(X.columns),"day":day,"target":"capacity_factor","capacity_delay_days":14},out/f"day{day}.joblib")
summary = pd.DataFrame(results)
summary.to_csv(out/"metrics.csv",index=False)
print(summary.to_string(index=False))
