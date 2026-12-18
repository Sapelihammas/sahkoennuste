"""Experimental V2 inference; does not publish to the live website."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import holidays
from collect_live_weather import collect, VARIABLES

def weather_wide(frame):
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["startTime"], utc=True)
    cols = [c for c in VARIABLES if c in frame]
    wide = frame.pivot_table(index="timestamp", columns="city", values=cols)
    wide.columns = [f"{v}_{city}" for v, city in wide.columns]
    return wide.sort_index().resample("1h").mean()

def run():
    origin = pd.Timestamp.now(tz="UTC")
    live = weather_wide(collect())
    prices = pd.read_csv("history/prices.csv")
    prices["timestamp"] = pd.to_datetime(prices["startTime"], utc=True)
    prices = prices.drop_duplicates("timestamp").set_index("timestamp")
    prices = prices["price_excl_vat"].resample("1h").mean().to_frame("price")
    grid = pd.read_csv("history/fingrid.csv")
    grid["timestamp"] = pd.to_datetime(grid["timestamp"], utc=True)
    grid = grid.drop_duplicates("timestamp").set_index("timestamp").resample("1h").mean(numeric_only=True)
    archive = weather_wide(pd.read_csv("history/weather.csv"))
    # Use recent GFS estimates only for historical weather gaps.
    weather = archive.combine_first(live.reindex(columns=archive.columns))
    history = prices.join(grid, how="outer").join(weather, how="outer")
    history = history.loc[history.index < origin.floor("h")].sort_index().asfreq("1h")
    start = origin.tz_convert("Europe/Helsinki").normalize() + pd.DateOffset(days=1)
    end = start + pd.DateOffset(days=5)
    targets = pd.date_range(start, end, freq="1h", inclusive="left").tz_convert("UTC")
    history = history.reindex(pd.date_range(history.index.min(), targets[-1], freq="1h"))
    output = []
    for day in range(1, 6):
        bundle = joblib.load(f"models/price_model_v2_day{day}.joblib")
        lag = bundle["history_lag_hours"]
        idx = targets[(targets.tz_convert("Europe/Helsinki").date == (start + pd.DateOffset(days=day-1)).date())]
        local = idx.tz_convert("Europe/Helsinki")
        features = pd.DataFrame(index=idx)
        features["hour"] = local.hour
        features["weekday"] = local.dayofweek
        features["month"] = local.month
        features["weekend"] = (local.dayofweek >= 5).astype(int)
        features["hour_sin"] = np.sin(2*np.pi*local.hour/24)
        features["hour_cos"] = np.cos(2*np.pi*local.hour/24)
        fi = holidays.Finland(years=list(set(local.year)))
        features["holiday"] = [int(d in fi) for d in local.date]
        columns = {}
        for col in history:
            for offset in sorted(set([lag,168,336])):
                columns[f"{col}_lag_{offset}"] = history[col].shift(offset).reindex(idx)
            for window, minimum in [(24,18),(168,120)]:
                columns[f"{col}_mean_{window}"] = history[col].shift(lag).rolling(window,min_periods=minimum).mean().reindex(idx)
        features = pd.concat([features,pd.DataFrame(columns,index=idx)],axis=1)
        forecast = live.reindex(idx).rename(columns={f"{v}_{city}":f"{v}_forecast_{city}" for v in VARIABLES for city in live_city_names()})
        features = features.join(forecast)
        missing = set(bundle["features"]) - set(features.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")
        X = features[bundle["features"]]
        forecast_cols = [c for c in X if "_forecast_" in c]
        if not forecast_cols or X[forecast_cols].isna().any().any():
            raise ValueError("Incomplete future weather")
        print(f"Day {day}: missing feature values {X.isna().mean().mean():.1%}")
        missing_rates = X.isna().mean()
        for name, rate in missing_rates[missing_rates > 0].sort_values(ascending=False).items():
            print(f"Day {day} missing {name}: {rate:.1%}")
        predictions = bundle["model"].predict(X)
        if not np.isfinite(predictions).all():
            raise ValueError("Non-finite predictions")
        for timestamp, price in zip(idx,predictions):
            output.append({"start":timestamp.isoformat(),"price_excl_vat":round(float(price),4),"price":round(float(price)*1.255,4)})
    result = {"updated":origin.isoformat(),"model":"experimental_v2","validated":False,"unit":"snt/kWh","forecast_hourly":output}
    Path("forecast_v2_test.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"Saved {len(output)} experimental hourly predictions")

def live_city_names():
    from collect_live_weather import CITIES
    return CITIES

if __name__ == "__main__":
    run()
