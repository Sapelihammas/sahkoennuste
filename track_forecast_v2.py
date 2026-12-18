"""Archive forecasts and evaluate against complete hourly price observations."""
from pathlib import Path
import json
import hashlib
import pandas as pd

ROOT = Path("history/forecast_v2")
ROOT.mkdir(parents=True, exist_ok=True)

def archive(source="forecast_v2_test.json"):
    raw = Path(source).read_bytes()
    data = json.loads(raw)
    origin = pd.Timestamp(data["updated"]).tz_convert("UTC")
    key = origin.strftime("%Y%m%dT%H%M%SZ") + "_" + hashlib.sha256(raw).hexdigest()[:12]
    dest = ROOT / (key + ".json")
    if not dest.exists():
        dest.write_bytes(raw)
    return dest

def evaluate():
    prices = pd.read_csv("history/prices.csv")
    prices["time"] = pd.to_datetime(prices["startTime"], utc=True)
    prices = prices.drop_duplicates("time").set_index("time").sort_index()
    # Require four quarter-hour observations for current market data.
    hourly = prices["price_excl_vat"].resample("1h").agg(["mean", "count"])
    actual = hourly.loc[hourly["count"] == 4, "mean"]
    rows = []
    for path in sorted(ROOT.glob("*.json")):
        d = json.loads(path.read_text())
        origin = pd.Timestamp(d["updated"]).tz_convert("UTC")
        for r in d["forecast_hourly"]:
            target = pd.Timestamp(r["start"]).tz_convert("UTC")
            if target not in actual.index or target <= origin:
                continue
            # Exclude forecasts issued after the usual day-ahead publication
            # window; use a conservative noon local cutoff.
            cutoff = target.tz_convert("Europe/Helsinki").normalize() - pd.DateOffset(days=1) + pd.Timedelta(hours=12)
            if origin >= cutoff:
                continue
            day = (target.tz_convert("Europe/Helsinki").date() - origin.tz_convert("Europe/Helsinki").date()).days
            error = float(r["price_excl_vat"]) - float(actual.loc[target])
            rows.append(dict(issued_at=origin, target=target, day=day, error=error, absolute_error=abs(error), squared_error=error**2))
    df = pd.DataFrame(rows, columns=["issued_at","target","day","error","absolute_error","squared_error"])
    df.to_csv(ROOT / "errors.csv", index=False)
    if not df.empty:
        summary = df.groupby("day").agg(n=("error","size"),mae=("absolute_error","mean"),bias=("error","mean"),rmse=("squared_error","mean"))
        summary["rmse"] = summary["rmse"] ** 0.5
        summary.to_csv(ROOT / "metrics.csv")
        print(summary)
    else:
        print("No eligible matched forecasts yet")

if __name__ == "__main__":
    print("Archived", archive())
    evaluate()
