"""Cache exact 00 UTC GFS runs. All times are known only after the run is released.
Use one run per day (issue 08 UTC), never a reanalysis or stitched future run.
The free Open-Meteo API is intended for non-commercial research.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import re
import zipfile
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import numpy as np
import pandas as pd

URL = "https://single-runs-api.open-meteo.com/v1/forecast"
CITIES = {
    "helsinki": (60.1699,24.9384), "tampere": (61.4978,23.7610),
    "vaasa": (63.0951,21.6165), "oulu": (65.0121,25.4651),
    "rovaniemi": (66.5039,25.7294),
}
VARIABLES = ["temperature_2m","wind_speed_100m","shortwave_radiation"]
TZ = "Europe/Helsinki"
FIRST_RUN = "2026-04-04"
CACHE = Path("weather_run_cache")
BOOTSTRAP = Path("history/weather_bootstrap")
# Temperature proxy weighted towards population; not a measured demand estimate.
TEMP_WEIGHTS = np.array([.36,.25,.13,.16,.10])
WIND_WEIGHTS = np.array([.10,.10,.34,.32,.14])
COLS = ["target","lead","temp","heating","wind","wind_proxy","coastal_wind",
        "solar","wind_spread"]
_LOCK = threading.Lock()
_NEXT_CALL = 0.0


def expected_targets(issue):
    """Finnish calendar days 1–14 after the dated UTC 00 run."""
    midnight = pd.Timestamp(issue).tz_localize(TZ).normalize()
    return pd.date_range(midnight+pd.DateOffset(days=1), midnight+pd.DateOffset(days=15),
                         freq="h", inclusive="left").tz_convert("UTC")


def parse_run(payload, issue):
    if not isinstance(payload,list) or len(payload)!=len(CITIES):
        raise ValueError("Expected five GFS locations")
    times = expected_targets(issue)
    temps,winds,solar = [],[],[]
    for (city,(lat,lon)), result in zip(CITIES.items(),payload):
        if abs(result["latitude"]-lat)>.75 or abs(result["longitude"]-lon)>.75:
            raise ValueError(f"GFS city coordinates invalid for {city}")
        units=result.get("hourly_units",{})
        if units.get("wind_speed_100m")!="m/s":
            raise ValueError("Unexpected wind units")
        frame=pd.DataFrame(result["hourly"])
        frame.index=pd.DatetimeIndex(pd.to_datetime(frame.pop("time"),utc=True))
        if (frame.index[0] != pd.Timestamp(issue,tz="UTC")
                or not frame.index.is_unique or not times.isin(frame.index).all()):
            raise ValueError("GFS response is not the requested exact long-range run")
        frame=frame.reindex(times)
        if not np.isfinite(frame[VARIABLES].to_numpy(dtype=float)).all():
            raise ValueError("Missing or nonfinite forecast weather")
        if (frame.wind_speed_100m<0).any() or (frame.wind_speed_100m>80).any():
            raise ValueError("Nonphysical wind values")
        temps.append(frame.temperature_2m.to_numpy())
        winds.append(frame.wind_speed_100m.to_numpy())
        solar.append(frame.shortwave_radiation.to_numpy())
    t,w,s=np.array(temps).T,np.array(winds).T,np.array(solar).T
    # Approximate turbine power shape: only a feature, not actual wind generation.
    power=np.clip((w**3-3**3)/(12**3-3**3),0,1)
    power[w>25]=0
    date=times.tz_convert(TZ).tz_localize(None).normalize()
    out=pd.DataFrame({"target":times,"lead":(date-pd.Timestamp(issue)).days,
        "temp":t@TEMP_WEIGHTS,"heating":np.maximum(17-t,0)@TEMP_WEIGHTS,
        "wind":w@WIND_WEIGHTS,"wind_proxy":power@WIND_WEIGHTS,
        "coastal_wind":w[:,2:4].mean(axis=1),"solar":s@TEMP_WEIGHTS,
        "wind_spread":w.std(axis=1)})
    return out[COLS]


def read_cached(path,issue):
    df=pd.read_csv(path,parse_dates=["target"])
    df["target"]=pd.to_datetime(df.target,utc=True)
    if list(df.columns)!=COLS or not pd.DatetimeIndex(df.target).equals(expected_targets(issue)):
        raise ValueError("Invalid cached run")
    if not np.isfinite(df.iloc[:,1:].to_numpy(dtype=float)).all():
        raise ValueError("Invalid cached weather")
    return df


def fetch_run(issue,cache=CACHE):
    global _NEXT_CALL
    issue=str(pd.Timestamp(issue).date())
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    path=cache/f"{issue}.csv.gz"
    if path.exists():
        try:return read_cached(path,issue)
        except (ValueError,OSError):pass
    params={"latitude":",".join(str(v[0]) for v in CITIES.values()),
            "longitude":",".join(str(v[1]) for v in CITIES.values()),
            "hourly":",".join(VARIABLES),"models":"gfs_global","wind_speed_unit":"ms",
            "timezone":"GMT","forecast_days":16,"run":issue+"T00:00"}
    for attempt in range(3):
        try:
            # At most 1.5 multi-location calls per second (5 locations each).
            with _LOCK:
                wait=max(0,_NEXT_CALL-time.monotonic())
                _NEXT_CALL=max(_NEXT_CALL,time.monotonic())+.7
            time.sleep(wait)
            req=Request(URL+"?"+urlencode(params),headers={"User-Agent":"Sahkoennuste/1.0"})
            with urlopen(req,timeout=60) as response:
                payload=json.load(response)
            df=parse_run(payload,issue)
            tmp=path.with_name(path.name+".tmp")
            df.to_csv(tmp,index=False,compression="gzip",float_format="%.5f")
            tmp.replace(path)
            return df
        except Exception as e:
            if attempt==2:raise RuntimeError(f"{issue}: {e}") from e
            time.sleep(3*(attempt+1))


def latest_issue(now=None):
    now=pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    # Use at least 8 h after model initialisation, deliberately later than
    # the usual 4–6-hour global-model publication delay.
    return (now-pd.Timedelta(hours=8)).date()


def seed_cache(cache=CACHE,bootstrap=BOOTSTRAP):
    """Populate missing cache entries from a reproducible repository bootstrap.
    Validate names; never extract arbitrary paths or overwrite newer cache data.
    """
    cache=Path(cache);bootstrap=Path(bootstrap);loaded=0
    for p in sorted(bootstrap.glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                name=info.filename
                if not re.fullmatch(r"(?:\d{4}-\d{2}-\d{2}\.csv\.gz|prior/prior-\d{4}-\d{2}-\d{2}-\d{4}-\d{2}-\d{2}\.csv\.gz)",name):
                    raise ValueError(f"Unexpected seed cache name: {name}")
                path=cache/name
                if path.exists():continue
                if info.file_size>2_000_000:raise ValueError("Oversized bootstrap entry")
                path.parent.mkdir(parents=True,exist_ok=True)
                temp=path.with_name(path.name+".tmp")
                temp.write_bytes(z.read(info));temp.replace(path);loaded+=1
    print(f"Seeded {loaded} cached GFS files from repository archive",flush=True)
    return loaded


def collect(start,end,cache=CACHE,workers=4):
    seed_cache(cache)
    dates=pd.date_range(start,end,freq="D")
    missing=[str(x.date()) for x in dates if not (Path(cache)/f"{x.date()}.csv.gz").exists()]
    print(f"GFS: {len(dates)} origins; {len(missing)} new runs",flush=True)
    failures=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(fetch_run,d,cache):d for d in missing}
        for n,f in enumerate(as_completed(futures),1):
            try:f.result()
            except Exception as e:failures.append(str(e));print(e,flush=True)
            if n%10==0 or n==len(missing):print(f"GFS collection {n}/{len(missing)}; failures {len(failures)}",flush=True)
    coverage=1-len(failures)/max(1,len(dates))
    if coverage<.9 or not (Path(cache)/f"{end}.csv.gz").exists():
        raise RuntimeError(f"Incomplete GFS archive; coverage {coverage:.1%}")
    return coverage


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",default=FIRST_RUN);p.add_argument("--end",default=str(latest_issue()))
    p.add_argument("--cache",default=str(CACHE));p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    collect(args.start,args.end,Path(args.cache),args.workers)
