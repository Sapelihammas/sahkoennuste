import csv
import json
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlencode

API_URL = "https://sahkotin.fi/prices"

START = datetime(2023, 1, 1, tzinfo=timezone.utc)

END = datetime.now(timezone.utc).replace(
    hour=0, minute=0, second=0, microsecond=0
)

FOLDER = Path("history")
FOLDER.mkdir(exist_ok=True)

FILE = FOLDER / "prices.csv"


def timestamp(value):
    return value.isoformat().replace("+00:00", "Z")


def fetch_prices(start, end):
    params = urlencode({
        "start": timestamp(start),
        "end": timestamp(end)
    })

    url = f"{API_URL}?quarter&fix&{params}"

    request = Request(
        url,
        headers={
            "User-Agent": "Sahkoennuste/1.0",
            "Accept": "application/json"
        }
    )

    for attempt in range(5):
        time.sleep(3)

        try:
            with urlopen(request, timeout=60) as response:
                result = json.load(response)

            return result["prices"]

        except Exception as error:
            print(f"Attempt {attempt + 1}: {error}")

            if attempt == 4:
                raise

            time.sleep(15 * (attempt + 1))


def main():
    records = {}

    if FILE.exists():
        with FILE.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                records[row["startTime"]] = row

    current = START

    if records:
        latest = max(
            datetime.fromisoformat(key)
            for key in records
        )

        current = max(
            START, latest - timedelta(days=2)
        )

    while current < END:
        next_date = min(
            current + timedelta(days=30), END
        )

        rows = fetch_prices(current, next_date)

        if not rows:
            raise RuntimeError(
                f"No prices returned for {current}"
            )

        for row in rows:
            date = datetime.fromisoformat(
                row["date"].replace("Z", "+00:00")
            ).astimezone(timezone.utc)

            if not current <= date < next_date:
                continue

            key = date.isoformat()

            records[key] = {
                "startTime": key,
                "price_excl_vat": float(row["value"])
            }

        print(
            f"{current.date()} - "
            f"{next_date.date()}: {len(rows)} rows"
        )

        current = next_date

    temporary = FILE.with_suffix(".tmp")

    with temporary.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "startTime",
                "price_excl_vat"
            ]
        )

        writer.writeheader()

        for key in sorted(records):
            writer.writerow(records[key])

    temporary.replace(FILE)

    print(f"Saved {len(records)} price records")
    print("Source: https://sahkotin.fi/api")
    print("Unit: cents/kWh excluding VAT")


if __name__ == "__main__":
    main()
