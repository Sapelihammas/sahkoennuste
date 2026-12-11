"""Refresh recent historical inputs for experimental forecasts."""
import os
import time
import pandas as pd
import requests
from collect_weather import CITIES, VARIABLES
from collect_prices import fetch_prices

end = pd.Timestamp.now(tz="UTC").floor("h")
start = end - pd.Timedelta(days=22)

def merge(path, fresh, keys):
    old = pd.read_csv(path)
    for frame in (old,fresh):
        frame[keys[0]] = pd.to_datetime(frame[keys[0]],utc=True,format="mixed")
    result = pd.concat([old,fresh],ignore_index=True).drop_duplicates(keys,keep="last").sort_values(keys)
    result.to_csv(path,index=False)
    print(path, len(fresh), "recent rows")

def main():
    rows = fetch_prices(start.to_pydatetime(),end.to_pydatetime())
    fresh = pd.DataFrame([{"startTime":r["date"],"price_excl_vat":float(r["value"])} for r in rows])
    merge("history/prices.csv",fresh,["startTime"])
    series = []
    for name,dataset in {"consumption":124,"production":74,"wind":181,"nuclear":188}.items():
        rows = []
        current = start
        while current < end:
            stop = min(current+pd.Timedelta(days=2),end)
            page = 1
            while True:
                response = requests.get(f"https://data.fingrid.fi/api/datasets/{dataset}/data",headers={"x-api-key":os.environ["FINGRID_API_KEY"]},params={"startTime":current.isoformat(),"endTime":stop.isoformat(),"pageSize":1000,"page":page},timeout=60)
                if response.status_code == 429:
                    time.sleep(60)
                    response = requests.get(response.url,headers={"x-api-key":os.environ["FINGRID_API_KEY"]},timeout=60)
                response.raise_for_status()
                batch = response.json()["data"]
                rows.extend(batch)
                time.sleep(2.2)
                if len(batch)<1000: break
                page += 1
            current = stop
        df = pd.DataFrame(rows).drop_duplicates("startTime")
        df.index = pd.to_datetime(df["startTime"],utc=True,format="mixed")
        series.append(df["value"].resample("1h").mean().rename(name))
    grid = pd.concat(series,axis=1)
    grid["net_import"] = grid["consumption"]-grid["production"]
    grid = grid.loc[grid.index<end]
    merge("history/fingrid.csv",grid.rename_axis("timestamp").reset_index(),["timestamp"])
    rows = []
    for city,(lat,lon) in CITIES.items():
        response = requests.get("https://api.open-meteo.com/v1/forecast",params={"latitude":lat,"longitude":lon,"hourly":",".join(VARIABLES),"timezone":"GMT","wind_speed_unit":"ms","past_days":22,"forecast_days":1},timeout=60)
        response.raise_for_status()
        df = pd.DataFrame(response.json()["hourly"]).rename(columns={"time":"startTime"})
        df["startTime"] = pd.to_datetime(df["startTime"],utc=True)
        df["city"] = city
        rows.append(df.loc[(df["startTime"]>=start)&(df["startTime"]<end)])
    # Recent model-based weather estimates are a proxy for delayed ERA5 observations.
    merge("history/weather.csv",pd.concat(rows),["startTime","city"])

if __name__ == "__main__":
    main()
