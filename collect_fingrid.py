import os
import time
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone

API_KEY = os.environ["FINGRID_API_KEY"]
BASE_URL = "https://data.fingrid.fi/api/datasets"

DATASETS = {
    "consumption": 124,
    "production": 74,
    "wind": 181,
    "nuclear": 188,
}

START = datetime(2023, 1, 1, tzinfo=timezone.utc)
END = datetime.now(timezone.utc).replace(
    hour=0, minute=0, second=0, microsecond=0
)

headers = {"x-api-key": API_KEY}
session = requests.Session()

os.makedirs("history", exist_ok=True)

def fetch_dataset(name, dataset_id):
    rows = []
    current = START

    while current < END:
        stop = min(current + timedelta(days=7), END)
        page = 1

        while True:
            params = {
                "startTime": current.isoformat(),
                "endTime": stop.isoformat(),
                "pageSize": 1000,
                "page": page,
            }

            url = f"{BASE_URL}/{dataset_id}/data"

            for attempt in range(6):
                response = session.get(
                    url,
                    headers=headers,
                    params=params,
                    timeout=60,
                )

                if response.status_code == 429:
                    time.sleep(60)
                    continue

                response.raise_for_status()
                break
            else:
                raise RuntimeError("API rate limit exceeded")

            result = response.json()
            data = result["data"]
            rows.extend(data)

            time.sleep(2.1)

            if len(data) < 1000:
                break

            page += 1

        print(name, current.date(), len(rows), flush=True)
        current = stop

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(
        subset=["startTime", "endTime"]
    )

    df["timestamp"] = pd.to_datetime(
        df["startTime"], utc=True, format="mixed"
    )

    df = df[
        (df["timestamp"] >= START)
        & (df["timestamp"] < END)
    ]

    df = df.set_index("timestamp")
    hourly = df["value"].resample("1h").mean()
    return hourly.rename(name)

results = []

for name, dataset_id in DATASETS.items():
    results.append(fetch_dataset(name, dataset_id))

df = pd.concat(results, axis=1).sort_index()

df["net_import"] = (
    df["consumption"] - df["production"]
)

df.to_csv("history/fingrid.csv")

print("Fingrid history saved")
print("Rows:", len(df))
print(df.isna().sum())
