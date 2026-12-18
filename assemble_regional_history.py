from pathlib import Path
import pandas as pd
from collect_regional_weather import POINTS, VARIABLES
files=list(Path("regional_download").rglob("*.csv"))
assert files, "No archive files"
df=pd.concat((pd.read_csv(p) for p in files),ignore_index=True)
df["time"]=pd.to_datetime(df.time,utc=True)
fields=[f"{v}_previous_day{d}" for d in range(1,6) for v in VARIABLES]
expected=pd.date_range("2024-12-01","2026-12-01",freq="h",inclusive="left",tz="UTC")
assert set(df.city)=={p[0] for p in POINTS}
assert not df.duplicated(["city","time"]).any()
assert not df[fields].isna().any().any()
for city,g in df.groupby("city"):
    assert pd.DatetimeIndex(g.time.sort_values()).equals(expected), city
df.sort_values(["city","time"]).to_csv("history/regional_weather_history.csv",index=False)
print(f"Validated {len(df)} rows, {len(fields)*len(df)} weather values")
