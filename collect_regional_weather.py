from pathlib import Path
import time
import requests
import pandas as pd

# Geographic pilot points, not verified turbine locations or capacity weights.
POINTS = [
("Kristiinankaupunki",62.27,21.38),("Narpio",62.47,21.33),("Teuva",62.48,21.74),
("Korsnas",62.78,21.19),("Maalahti",62.94,21.55),("Vaasa",63.10,21.62),
("Voyri",63.13,22.25),("Uusikaarlepyy",63.52,22.53),("Kokkola",63.84,23.13),
("Kannus",63.90,23.91),("Kalajoki",64.26,23.95),("Pyhajoki",64.47,24.26),
("Raahe",64.68,24.48),("Siikajoki",64.81,24.76),("Ii",65.32,25.37),
("Simo",65.66,25.06),("Kemi",65.74,24.56),("Tervola",66.08,24.81),
("Pudasjarvi",65.36,26.99),("Utajarvi",64.76,26.41),("Vaala",64.56,26.84),
("Siikalatva",64.27,25.87),("Haapavesi",64.14,25.37),("Ylivieska",64.07,24.54),
("Nivala",63.93,24.96),("Pyhajarvi",63.68,25.98),("Kauhajoki",62.43,22.18),
("Kankaanpaa",61.80,22.40),("Pori",61.49,21.80),("Sodankyla",67.42,26.59)]
VARIABLES = ["wind_speed_100m","wind_speed_10m","wind_direction_10m","temperature_2m"]
def main():
    end = pd.Timestamp.now(tz="UTC").normalize()-pd.Timedelta(days=2)
    start = end-pd.Timedelta(days=6)
    fields = [f"{v}_previous_day{d}" for d in range(1,6) for v in VARIABLES]
    frames=[]
    for name,lat,lon in POINTS:
        params=dict(latitude=lat,longitude=lon,hourly=",".join(fields),models="gfs_global",timezone="GMT",wind_speed_unit="ms",start_date=str(start.date()),end_date=str(end.date()))
        print(f"Fetching {name}", flush=True)
        for attempt in range(4):
            try:
                r=requests.get("https://previous-runs-api.open-meteo.com/v1/forecast",params=params,timeout=(15,60))
                if r.status_code not in (429,500,502,503,504): break
                r.raise_for_status()
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                print(f"{name}: attempt {attempt+1}: {exc}", flush=True)
                if attempt == 3: raise
                time.sleep(10*(2**attempt))
        r.raise_for_status()
        df=pd.DataFrame(r.json()["hourly"])
        if not set(fields).issubset(df) or df[fields].isna().any().any():
            raise ValueError(f"Incomplete archived forecasts: {name}")
        df["city"]=name
        frames.append(df)
        print(f"Completed {name}: {len(df)} rows", flush=True)
        time.sleep(1)
    result=pd.concat(frames,ignore_index=True)
    assert not result.duplicated(["city","time"]).any()
    assert result.city.nunique()==30
    path=Path("history/regional_weather_pilot.csv")
    path.parent.mkdir(exist_ok=True)
    result.to_csv(path,index=False)
    print(f"Saved {len(result)} rows, {result.city.nunique()} locations")
if __name__=="__main__":
    main()
