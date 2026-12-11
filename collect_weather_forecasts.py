from pathlib import Path
from datetime import datetime, timedelta, timezone

import time
import requests
import pandas as pd

HISTORY = Path("history")
HISTORY.mkdir(exist_ok=True)

OUTPUT = HISTORY / "weather_forecasts.csv"

URL = (
    "https://previous-runs-api.open-meteo.com"
    "/v1/forecast"
)

CITIES = {
    "Helsinki": (60.1699, 24.9384),
    "Tampere": (61.4978, 23.7610),
    "Vaasa": (63.0951, 21.6165),
    "Oulu": (65.0121, 25.4651),
    "Rovaniemi": (66.5039, 25.7294),
}

VARIABLES = [
    "temperature_2m",
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_10m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation",
]

DAYS = [1, 2, 3, 4, 5]

HOURLY = [
    f"{variable}_previous_day{day}"
    for day in DAYS
    for variable in VARIABLES
]

START = pd.Timestamp("2024-01-01")

END = pd.Timestamp(
    datetime.now(timezone.utc).date()
) - pd.Timedelta(days=2)

MODEL = "gfs_global"

session = requests.Session()

def fetch_weather(city, lat, lon, start, end):

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(HOURLY),
        "timezone": "GMT",
        "wind_speed_unit": "ms",
        "models": MODEL,
    }

    for attempt in range(5):

        try:
            response = session.get(
                URL,
                params=params,
                timeout=120
            )

            if response.status_code == 429:
                wait = 60 * (attempt + 1)
                print("Rate limit. Waiting", wait)
                time.sleep(wait)
                continue

            response.raise_for_status()

            payload = response.json()

            if "hourly" not in payload:
                raise ValueError(str(payload))

            hourly = pd.DataFrame(
                payload["hourly"]
            )

            hourly["startTime"] = pd.to_datetime(
                hourly.pop("time"),
                utc=True
            )

            hourly["city"] = city

            missing = [
                column for column in HOURLY
                if column not in hourly.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing columns: {missing}"
                )

            return hourly

        except (
            requests.RequestException,
            ValueError
        ) as error:

            print("Attempt failed:", error)

            if attempt == 4:
                raise

            time.sleep(10 * (attempt + 1))

    raise RuntimeError("Weather download failed")


frames = []

for city, (lat, lon) in CITIES.items():

    current = START

    while current <= END:

        chunk_end = min(
            current + pd.Timedelta(days=89),
            END
        )

        print(
            city,
            current.date(),
            chunk_end.date(),
            flush=True
        )

        frame = fetch_weather(
            city,
            lat,
            lon,
            current,
            chunk_end
        )

        frames.append(frame)

        current = chunk_end + pd.Timedelta(
            days=1
        )

        time.sleep(2)

data = pd.concat(
    frames,
    ignore_index=True
)

data = data.drop_duplicates(
    subset=["startTime", "city"]
)

data = data.sort_values(
    ["startTime", "city"]
)

data = data[
    ["startTime", "city"] + HOURLY
]

data["model"] = MODEL

print("\nWEATHER FORECAST HISTORY")
print("Rows:", len(data))
print("Start:", data["startTime"].min())
print("End:", data["startTime"].max())
print("Cities:", data["city"].nunique())

print("\nDATA COVERAGE (%)")

coverage = (
    data[HOURLY].notna().mean() * 100
).round(2)

print(coverage.to_string())

if data[HOURLY].notna().sum().sum() == 0:
    raise ValueError("No valid forecast data")

data.to_csv(
    OUTPUT,
    index=False
)

print("\nWeather forecast history saved!")
print(OUTPUT)
