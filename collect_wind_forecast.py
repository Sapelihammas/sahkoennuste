"""Capture prospective wind forecasts; never backfill historical forecast vintages."""
import os
from pathlib import Path
import pandas as pd
import requests

def collect():
    start = pd.Timestamp.now(tz="UTC")
    end = start + pd.Timedelta(hours=72)
    response = requests.get(
        "https://data.fingrid.fi/api/datasets/245/data",
        headers={"x-api-key": os.environ["FINGRID_API_KEY"]},
        params={"startTime": start.floor("15min").isoformat(),
                "endTime": end.isoformat(), "pageSize": 1000, "page": 1},
        timeout=60,
    )
    response.raise_for_status()
    retrieved = pd.Timestamp.now(tz="UTC")
    data = pd.DataFrame(response.json()["data"])
    data["target"] = pd.to_datetime(data["startTime"], utc=True, format="mixed")
    data["wind_mw"] = pd.to_numeric(data["value"], errors="raise")
    data = data.loc[(data["target"] >= retrieved.ceil("15min")) &
                    (data["target"] < end)].copy()
    if data.empty or data["target"].duplicated().any() or data["wind_mw"].isna().any() or (data["wind_mw"] < 0).any():
        raise ValueError("Invalid wind forecast")
    data["retrieved_at"] = retrieved
    # Conservative cutoff before day-ahead auction; exclude already priced targets.
    local = data["target"].dt.tz_convert("Europe/Helsinki")
    cutoff = local.dt.normalize() - pd.DateOffset(days=1) + pd.Timedelta(hours=12)
    data["eligible_for_price_training"] = retrieved < cutoff
    root = Path("history/wind_forecast_snapshots")
    root.mkdir(parents=True, exist_ok=True)
    path = root / (retrieved.strftime("%Y%m%dT%H%M%S%fZ") + ".csv")
    data[["retrieved_at","target","wind_mw","eligible_for_price_training"]].sort_values("target").to_csv(path,index=False,mode="x")
    print("Saved", len(data), "quarter-hour forecasts;", int(data["eligible_for_price_training"].sum()), "eligible before cutoff")
    return path

if __name__ == "__main__":
    collect()
