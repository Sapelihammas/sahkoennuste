import json
import statistics
from datetime import datetime, timedelta, timezone
from urllib.request import urlopen, Request
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Helsinki")
API_URL = "https://api.porssisahko.net/v2/latest-prices.json"


def fetch_prices():
    request = Request(
        API_URL,
        headers={
            "User-Agent": "Sahkoennuste/0.2",
            "Accept": "application/json"
        }
    )

    with urlopen(request, timeout=30) as response:
        data = json.load(response)

    return sorted([
        {
            "start": row["startDate"],
            "end": row["endDate"],
            "price": float(row["price"])
        }
        for row in data["prices"]
    ], key=lambda row: row["start"])


def parse_date(value):
    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )


def create_forecast(prices):
    now = datetime.now(timezone.utc)

    history = [
        row["price"]
        for row in prices
        if parse_date(row["end"]) <= now
    ]

    if not history:
        raise ValueError("No historical prices")

    baseline = statistics.mean(history)
    today = now.astimezone(TZ).date()

    return [
        {
            "date": (
                today + timedelta(days=day)
            ).isoformat(),
            "price": round(baseline, 2)
        }
        for day in range(1, 181)
    ]


def main():
    prices = fetch_prices()
    forecast = create_forecast(prices)

    result = {
        "updated": datetime.now(
            timezone.utc
        ).isoformat(),
        "country": "FI",
        "unit": "snt/kWh",
        "source": API_URL,
        "model": "baseline_v0.2",
        "validated": False,
        "published": prices,
        "forecast": forecast
    }

    Path("docs").mkdir(exist_ok=True)

    Path("docs/data.json").write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("Price data saved successfully")


if __name__ == "__main__":
    main()
