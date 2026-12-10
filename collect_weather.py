import csv
import json
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlencode

API_URL = "https://archive-api.open-meteo.com/v1/archive"

CITIES = {
    "Helsinki": (60.1699, 24.9384),
    "Tampere": (61.4978, 23.7610),
    "Vaasa": (63.0951, 21.6165),
    "Oulu": (65.0121, 25.4651),
    "Rovaniemi": (66.5039, 25.7294)
}

VARIABLES = [
    "temperature_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
    "cloud_cover",
    "precipitation"
]

START = datetime(2023, 1, 1).date()
END = datetime.now(timezone.utc).date() - timedelta(days=7)

FOLDER = Path("history")
FOLDER.mkdir(exist_ok=True)

FILE = FOLDER / "weather.csv"

FIELDS = ["startTime", "city"] + VARIABLES


def fetch_weather(lat, lon, start, end):
    params = urlencode({
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(VARIABLES),
        "timezone": "GMT",
        "wind_speed_unit": "ms",
        "models": "era5"
    })

    request = Request(
        f"{API_URL}?{params}",
        headers={"User-Agent": "Sahkoennuste/1.0"}
    )

    for attempt in range(5):
        try:
            with urlopen(request, timeout=120) as response:
                return json.load(response)["hourly"]

        except Exception as error:
            print(f"Attempt {attempt + 1}: {error}")

            if attempt == 4:
                raise

            time.sleep(20 * (attempt + 1))


def main():
    records = {}

    if FILE.exists():
        with FILE.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = (row["startTime"], row["city"])
                records[key] = row

    for city, (lat, lon) in CITIES.items():
        existing = [
            datetime.fromisoformat(key[0]).date()
            for key in records
            if key[1] == city
        ]

        current = START

        if existing:
            current = max(
                START,
                max(existing) - timedelta(days=7)
            )

        while current <= END:
            next_date = min(
                current + timedelta(days=89), END
            )

            data = fetch_weather(
                lat, lon, current, next_date
            )

            for i, stamp in enumerate(data["time"]):
                stamp = datetime.fromisoformat(
                    stamp
                ).replace(
                    tzinfo=timezone.utc
                ).isoformat()

                row = {
                    "startTime": stamp,
                    "city": city
                }

                for variable in VARIABLES:
                    row[variable] = data[variable][i]

                records[(stamp, city)] = row

            print(
                f"{city}: {current} - {next_date}, "
                f"{len(data['time'])} rows"
            )

            current = next_date + timedelta(days=1)
            time.sleep(3)

    temporary = FILE.with_suffix(".tmp")

    with temporary.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=FIELDS
        )

        writer.writeheader()

        for key in sorted(records):
            writer.writerow(records[key])

    temporary.replace(FILE)

    print(f"Saved {len(records)} weather records")


if __name__ == "__main__":
    main()
