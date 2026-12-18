"""Collect current GFS forecasts and recent model weather in UTC."""
from pathlib import Path
import pandas as pd
import requests

CITIES = {
    "Helsinki": (60.1699, 24.9384),
    "Tampere": (61.4978, 23.7610),
    "Vaasa": (63.0951, 21.6165),
    "Oulu": (65.0121, 25.4651),
    "Rovaniemi": (66.5039, 25.7294),
}
VARIABLES = [
    "temperature_2m", "wind_speed_10m", "wind_speed_100m",
    "wind_direction_10m", "shortwave_radiation",
    "cloud_cover", "precipitation",
]
URL = "https://api.open-meteo.com/v1/forecast"

def collect():
    frames = []
    for city, (lat, lon) in CITIES.items():
        response = requests.get(URL, params={
            "latitude": lat, "longitude": lon,
            "hourly": ",".join(VARIABLES),
            "models": "gfs_global", "timezone": "GMT",
            "wind_speed_unit": "ms", "past_days": 7,
            "forecast_days": 7,
        }, timeout=90)
        response.raise_for_status()
        frame = pd.DataFrame(response.json()["hourly"])
        frame["startTime"] = pd.to_datetime(frame.pop("time"), utc=True)
        frame["city"] = city
        if frame[VARIABLES].isna().any().any():
            raise ValueError(f"Incomplete GFS weather for {city}")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["retrieved_at"] = pd.Timestamp.now(tz="UTC")
    path = Path("history/live_weather.csv")
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    data.to_csv(temporary, index=False)
    temporary.replace(path)
    return data

if __name__ == "__main__":
    print(f"Saved {len(collect())} weather rows")
