"""Experimental five-day hourly electricity price forecast."""
import json
from pathlib import Path
import joblib
import holidays
import numpy as np
import pandas as pd
import requests
from collect_weather import CITIES

def hourly(path, time):
    df = pd.read_csv(path)
    df[time] = pd.to_datetime(df[time], utc=True, format="mixed")
    return df.drop_duplicates(time).set_index(time).sort_index().resample("1h").mean(numeric_only=True)

def main():
    now = pd.Timestamp.now(tz="UTC")
    start = now.ceil("h")
    target = pd.date_range(start, periods=120, freq="h")
    prices = hourly("history/prices.csv", "startTime").rename(columns={"price_excl_vat":"price"})[["price"]]
    grid = hourly("history/fingrid.csv", "timestamp")
    w = pd.read_csv("history/weather.csv")
    w["timestamp"] = pd.to_datetime(w["startTime"], utc=True, format="mixed")
    w = w.pivot_table(index="timestamp", columns="city", values=w.select_dtypes(include="number").columns.tolist())
    w.columns = [f"{v}_{c}" for v,c in w.columns]
    history = prices.join(grid, how="outer").join(w, how="outer").sort_index()
    history = history.loc[history.index < now.floor("h")].reindex(pd.date_range(history.index.min(), target[-1], freq="h"))
    weather = {}
    variables = ["temperature_2m","wind_speed_10m","wind_speed_100m","wind_direction_10m","shortwave_radiation","cloud_cover","precipitation"]
    for city,(lat,lon) in CITIES.items():
        response = requests.get("https://api.open-meteo.com/v1/forecast", params={"latitude":lat,"longitude":lon,"hourly":",".join(variables),"timezone":"GMT","wind_speed_unit":"ms","forecast_days":7}, timeout=60)
        response.raise_for_status()
        df = pd.DataFrame(response.json()["hourly"])
        df.index = pd.to_datetime(df.pop("time"), utc=True)
        for v in variables:
            weather[f"{v}_forecast_{city}"] = df[v].reindex(target)
    weather = pd.DataFrame(weather,index=target)
    if weather.isna().any().any():
        raise ValueError("Incomplete live weather forecast")
    local = target.tz_convert("Europe/Helsinki")
    cal = pd.DataFrame({"hour":local.hour,"weekday":local.dayofweek,"month":local.month,"weekend":(local.dayofweek>=5).astype(int),"hour_sin":np.sin(2*np.pi*local.hour/24),"hour_cos":np.cos(2*np.pi*local.hour/24)},index=target)
    fi = holidays.Finland(years=list(set(local.year)))
    cal["holiday"] = [int(d in fi) for d in local.date]
    rows = []
    for day in range(1,6):
        bundle = joblib.load(f"models/price_model_v2_day{day}.joblib")
        lag = bundle["history_lag_hours"]
        idx = target[(day-1)*24:day*24]
        cols = {}
        for c in history:
            for offset in sorted(set([lag,168,336])):
                cols[f"{c}_lag_{offset}"] = history[c].shift(offset).reindex(idx)
            for window,minimum in [(24,18),(168,120)]:
                cols[f"{c}_mean_{window}"] = history[c].shift(lag).rolling(window,min_periods=minimum).mean().reindex(idx)
        features = pd.concat([cal.loc[idx],pd.DataFrame(cols,index=idx),weather.loc[idx]],axis=1)
        missing = set(bundle["features"]) - set(features.columns)
        if missing:
            raise ValueError(f"Unknown model features: {sorted(missing)}")
        X = features[bundle["features"]]
        coverage = float(X.notna().mean().mean())
        print(f"Day {day}: feature coverage {coverage:.1%}")
        if coverage < 0.7:
            raise ValueError("Historical inputs too incomplete")
        predictions = bundle["model"].predict(X)
        if not np.isfinite(predictions).all():
            raise ValueError("Non-finite predictions")
        for t,p in zip(idx,predictions):
            rows.append({"start":t.isoformat(),"end":(t+pd.Timedelta(hours=1)).isoformat(),"price_excl_vat":round(float(p),3),"model_day":day,"feature_coverage":round(coverage,3)})
    result = {"updated":now.isoformat(),"country":"FI","unit":"snt/kWh","vat_included":False,"model":"v2_experimental","forecast":rows}
    Path("docs").mkdir(exist_ok=True)
    Path("docs/data_v2_test.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"Saved {len(rows)} hourly predictions")

if __name__ == "__main__":
    main()
