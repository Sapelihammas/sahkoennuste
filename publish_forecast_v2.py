"""Publish five local calendar days of experimental V2 hourly price predictions.

This uses the trained V2 price bundles, not the experimental wind H ensemble.
Published market prices remain in docs/data.json, managed by the old workflow.
"""
from pathlib import Path
import json
import os
import time

import numpy as np
import pandas as pd

TZ = "Europe/Helsinki"
VAT = 1.255
CITIES = {
    "Helsinki": (60.1699, 24.9384),
    "Tampere": (61.4978, 23.7610),
    "Vaasa": (63.0951, 21.6165),
    "Oulu": (65.0121, 25.4651),
    "Rovaniemi": (66.5039, 25.7294),
}
VARIABLES = [
    "temperature_2m", "wind_speed_10m", "wind_speed_100m",
    "wind_direction_10m", "shortwave_radiation", "cloud_cover", "precipitation",
]
GRID_DATASETS = {"consumption": 124, "production": 74, "wind": 181, "nuclear": 188}
HISTORY = Path("history")
MODELS = Path("models")
OUTPUT = Path("docs/forecast-v2.json")


def target_hours(origin):
    """Five days starting tomorrow, respecting Finnish DST and midnight."""
    start = origin.tz_convert(TZ).normalize() + pd.DateOffset(days=1)
    end = start + pd.DateOffset(days=5)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def request_json(url, *, params, headers=None):
    import requests

    for attempt in range(4):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=90)
            if response.status_code == 429:
                raise RuntimeError("API rate limit")
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, RuntimeError, ValueError):
            if attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))


def recent_prices(start, end):
    from collect_prices import fetch_prices

    raw = pd.DataFrame(fetch_prices(start.to_pydatetime(), end.to_pydatetime()))
    raw["timestamp"] = pd.to_datetime(raw["date"], utc=True, format="mixed")
    s = raw.drop_duplicates("timestamp").set_index("timestamp")["value"].astype(float)
    s = s.loc[(s.index >= start) & (s.index < end)]
    hourly = s.resample("1h").agg(["mean", "count"])
    return hourly["mean"].where(hourly["count"] == 4).rename("price").to_frame()


def recent_grid(start, end):
    key = os.environ.get("FINGRID_API_KEY")
    if not key:
        raise RuntimeError("Missing FINGRID_API_KEY")
    result = []
    for name, dataset in GRID_DATASETS.items():
        records = []
        current = start
        while current < end:
            stop = min(current + pd.Timedelta(days=7), end)
            page = 1
            while True:
                data = request_json(
                    f"https://data.fingrid.fi/api/datasets/{dataset}/data",
                    headers={"x-api-key": key},
                    params={"startTime": current.isoformat(), "endTime": stop.isoformat(),
                            "pageSize": 1000, "page": page},
                )["data"]
                records.extend(data)
                time.sleep(2.2)
                if len(data) < 1000:
                    break
                page += 1
                if page > 100:
                    raise RuntimeError(f"Unexpected pagination for {name}")
            current = stop
        df = pd.DataFrame(records)
        if df.empty:
            raise ValueError(f"No data for {name}")
        df["timestamp"] = pd.to_datetime(df["startTime"], utc=True, format="mixed")
        df["end"] = pd.to_datetime(df["endTime"], utc=True, format="mixed")
        df["value"] = pd.to_numeric(df["value"], errors="raise")
        s = df.loc[(df.timestamp >= start) & (df.end <= end)].drop_duplicates(
            "timestamp").set_index("timestamp")["value"].sort_index()
        result.append(s.resample("1h").mean().rename(name))
        print(f"Fingrid {name}: {len(s)} recent observations", flush=True)
    grid = pd.concat(result, axis=1)
    grid["net_import"] = grid["consumption"] - grid["production"]
    return grid


def weather_wide(frame, columns):
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["startTime"], utc=True, format="mixed")
    wide = frame.pivot_table(index="timestamp", columns="city", values=columns)
    wide.columns = [f"{v}_{city}" for v, city in wide.columns]
    return wide.sort_index().resample("1h").mean()


def live_weather():
    frames = []
    for city, (lat, lon) in CITIES.items():
        payload = request_json("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon, "hourly": ",".join(VARIABLES),
            "models": "gfs_global", "timezone": "GMT", "wind_speed_unit": "ms",
            "past_days": 8, "forecast_days": 7,
        })
        frame = pd.DataFrame(payload["hourly"]).rename(columns={"time": "startTime"})
        frame["city"] = city
        frames.append(frame)
        print(f"GFS {city}: {len(frame)} hours", flush=True)
    return weather_wide(pd.concat(frames, ignore_index=True), VARIABLES)


def historical_inputs(origin, live):
    end = origin.floor("h")
    start = end - pd.Timedelta(days=17)
    price = recent_prices(start, end)
    grid = recent_grid(start, end)
    weather = pd.read_csv(HISTORY / "weather.csv")
    historical_variables = [v for v in VARIABLES if v in weather.columns]
    archive = weather_wide(weather, historical_variables)
    # ERA5 archive is delayed; use recent GFS estimates only for gaps.
    weather = archive.combine_first(live.reindex(columns=archive.columns))
    history = price.join(grid, how="outer").join(weather, how="outer")
    return history.loc[(history.index >= start) & (history.index < end)].sort_index()


def build_features(history, weather, idx, lag):
    import holidays

    local = idx.tz_convert(TZ)
    fi = holidays.Finland(years=sorted(set(local.year)))
    calendar = pd.DataFrame({
        "hour": local.hour, "weekday": local.dayofweek, "month": local.month,
        "weekend": (local.dayofweek >= 5).astype(int),
        "hour_sin": np.sin(2 * np.pi * local.hour / 24),
        "hour_cos": np.cos(2 * np.pi * local.hour / 24),
        "holiday": [int(d in fi) for d in local.date],
    }, index=idx)
    # Explicit regular UTC index is essential because shift uses rows, not time.
    history = history.reindex(pd.date_range(history.index.min(), idx[-1], freq="h"))
    columns = {}
    for c in history:
        for offset in sorted(set([lag, 168, 336])):
            columns[f"{c}_lag_{offset}"] = history[c].shift(offset).reindex(idx)
        for window, minimum in [(24, 18), (168, 120)]:
            columns[f"{c}_mean_{window}"] = history[c].shift(lag).rolling(
                window, min_periods=minimum).mean().reindex(idx)
    future = weather.reindex(idx).rename(columns={
        f"{v}_{city}": f"{v}_forecast_{city}" for v in VARIABLES for city in CITIES
    })
    return pd.concat([calendar, pd.DataFrame(columns, index=idx), future], axis=1)


def residual_stats(day):
    test = pd.read_csv(MODELS / f"test_predictions_v2_day{day}.csv")
    residual = (test.actual - test.predicted).dropna() * VAT
    if len(residual) < 500 or not np.isfinite(residual).all():
        raise ValueError(f"Invalid historical test residuals for day {day}")
    lo, hi = residual.quantile([.1, .9])
    return {"mae": round(float(residual.abs().mean()), 3),
            "residual_p10": round(float(lo), 3),
            "residual_p90": round(float(hi), 3),
            "n": int(len(residual))}


def predict(origin, history, weather):
    import joblib

    targets = target_hours(origin)
    rows, metrics = [], []
    for day, date in enumerate(dict.fromkeys(targets.tz_convert(TZ).date), start=1):
        idx = targets[targets.tz_convert(TZ).date == date]
        bundle = joblib.load(MODELS / f"price_model_v2_day{day}.joblib")
        if bundle["forecast_day"] != day or bundle["history_lag_hours"] < day * 24 + 24:
            raise ValueError("Unexpected model bundle metadata")
        features = build_features(history, weather, idx, bundle["history_lag_hours"])
        missing = set(bundle["features"]) - set(features.columns)
        if missing:
            raise ValueError(f"Missing model columns: {sorted(missing)}")
        X = features[bundle["features"]]
        X = X.replace([np.inf, -np.inf], np.nan)
        coverage = float(X.notna().mean().mean())
        forecasts = [c for c in X if "_forecast_" in c]
        price_features = [c for c in X if c.startswith("price_")]
        if not forecasts or X[forecasts].isna().any().any():
            raise ValueError("Incomplete GFS future weather")
        if not price_features or X[price_features].isna().any().any():
            raise ValueError("Incomplete historical prices")
        if coverage < .95:
            raise ValueError(f"Day {day}: feature coverage too low ({coverage:.1%})")
        for name in GRID_DATASETS:
            cols = [c for c in X if c.startswith(name + "_")]
            if not cols or X[cols].notna().mean().mean() < .9:
                raise ValueError(f"Day {day}: incomplete recent Fingrid {name}")
        pred = np.asarray(bundle["model"].predict(X)) * VAT
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite prediction")
        stats = residual_stats(day)
        metrics.append({"day": day, "coverage": round(coverage, 4), **stats})
        for stamp, value in zip(idx, pred):
            rows.append({"start": stamp.isoformat(),
                         "end": (stamp + pd.Timedelta(hours=1)).isoformat(),
                         "price": round(float(value), 3),
                         "lower": round(float(value + stats["residual_p10"]), 3),
                         "upper": round(float(value + stats["residual_p90"]), 3),
                         "day": day})
        print(f"Day {day}, {date}, input coverage {coverage:.1%}, {len(idx)} hours", flush=True)
    return {"updated": origin.isoformat(), "model": "price_v2_experimental",
            "live_validated": False, "country": "FI", "unit": "snt/kWh",
            "vat_included": True, "vat_rate": .255,
            "forecast_hourly": rows, "historical_test": metrics,
            "uncertainty_method": "historical_residual_p10_p90"}


def validate(result, origin):
    targets = target_hours(origin)
    rows = result["forecast_hourly"]
    times = pd.DatetimeIndex(pd.to_datetime([r["start"] for r in rows], utc=True))
    if not times.equals(targets) or len(result["historical_test"]) != 5:
        raise ValueError("Incomplete forecast time series")
    for row in rows:
        if not np.isfinite([row["price"], row["lower"], row["upper"]]).all():
            raise ValueError("Invalid forecast numbers")
        if row["lower"] > row["upper"]:
            raise ValueError("Invalid historical residual range")
        if pd.Timestamp(row["end"]) - pd.Timestamp(row["start"]) != pd.Timedelta(hours=1):
            raise ValueError("Invalid price interval")


def main():
    origin = pd.Timestamp.now(tz="UTC")
    weather = live_weather()
    history = historical_inputs(origin, weather)
    data = predict(origin, history, weather)
    validate(data, origin)
    OUTPUT.parent.mkdir(exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(OUTPUT)
    print(f"Published {len(data['forecast_hourly'])} hourly V2 estimates to {OUTPUT}")


if __name__ == "__main__":
    main()
