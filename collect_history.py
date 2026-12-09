import os
import csv
import json
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlencode

API_KEY = os.environ["FINGRID_API_KEY"]

BASE_URL = "https://data.fingrid.fi/api/datasets"

DATASETS = {
    124: "consumption",
    75: "wind_power"
}

START = datetime(2023, 1, 1, tzinfo=timezone.utc)
END = datetime.now(timezone.utc).replace(
    hour=0, minute=0, second=0, microsecond=0
)

FOLDER = Path("history")
FOLDER.mkdir(exist_ok=True)


def timestamp(value):
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_data(dataset, start, end):
    params = urlencode({
        "startTime": timestamp(start),
        "endTime": timestamp(end),
        "pageSize": 10000,
        "sortOrder": "asc"
    })

    url = f"{BASE_URL}/{dataset}/data?{params}"

    request = Request(
        url,
        headers={
            "x-api-key": API_KEY,
            "Accept": "application/json"
        }
    )

    for attempt in range(5):
        time.sleep(3)

        try:
            with urlopen(request, timeout=60) as response:
                result = json.load(response)

            rows = (
                result["data"]
                if isinstance(result, dict)
                else result
            )

            if len(rows) >= 10000:
                raise RuntimeError("Too many rows")

            return rows

        except Exception as error:
            print(f"Attempt {attempt + 1}: {error}")

            if attempt == 4:
                raise

            time.sleep(10 * (attempt + 1))


def collect(dataset, name):
    path = FOLDER / f"{name}.csv"
    records = {}

    if path.exists():
        with path.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                records[row["startTime"]] = row

    current = START

    if records:
        latest = max(
            datetime.fromisoformat(
                key.replace("Z", "+00:00")
            )
            for key in records
        )
        current = max(START, latest - timedelta(days=1))

    while current < END:
        next_date = min(
            current + timedelta(days=7), END
        )

        rows = fetch_data(dataset, current, next_date)

        if not rows:
            raise RuntimeError(
                f"No data: {name} {current}"
            )

        for row in rows:
            records[row["startTime"]] = {
                "startTime": row["startTime"],
                "endTime": row["endTime"],
                "value": row["value"]
            }

        print(
            f"{name}: {current.date()} - "
            f"{next_date.date()}: {len(rows)} rows"
        )

        current = next_date

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["startTime", "endTime", "value"]
        )
        writer.writeheader()

        for key in sorted(records):
            writer.writerow(records[key])

    temporary.replace(path)
    print(f"Saved {len(records)} rows to {path}")


def main():
    for dataset, name in DATASETS.items():
        collect(dataset, name)

    print("Historical data collection successful")
    print("Source: Fingrid Open Data, CC BY 4.0")


if __name__ == "__main__":
    main()
