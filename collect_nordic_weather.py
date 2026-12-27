"""Nordic weather proxies for the private challenger experiment.
Open-Meteo / NOAA GFS data, CC BY 4.0 (attribution required).
Free API use is non-commercial; no actual future weather is used.
"""
import argparse,json,time,threading,re,zipfile
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from pathlib import Path
import numpy as np
import pandas as pd
from collect_gfs_runs import expected_targets,FIRST_RUN,TZ,latest_issue
from collect_gfs_prior import START,END

POINTS={
    "se1_lulea":(65.5848,22.1567),
    "se2_sundsvall":(62.3908,17.3069),
    "se3_stockholm":(59.3293,18.0686),
    "se4_malmo":(55.6049,13.0038),
    "no3_trondheim":(63.4305,10.3951),
    "no2_kristiansand":(58.1467,7.9956),
    "no5_bergen":(60.3913,5.3221),
    "dk1_esbjerg":(55.4765,8.4594),
}
VARIABLES=["temperature_2m","wind_speed_100m"]
FEATURES=["nordic_heating","se_north_wind","se_south_wind","no_wind","dk_wind"]
CACHE=Path("nordic_weather_cache")
BOOTSTRAP=Path("history/nordic_weather_bootstrap")
EXACT="https://single-runs-api.open-meteo.com/v1/forecast"
PRIOR="https://previous-runs-api.open-meteo.com/v1/forecast"
_lock=threading.Lock();_next=0.

def request(url,params):
    global _next
    for attempt in range(3):
        try:
            with _lock:
                wait=max(0,_next-time.monotonic());_next=max(_next,time.monotonic())+1.1
            time.sleep(wait)
            common={"latitude":",".join(str(p[0]) for p in POINTS.values()),
                    "longitude":",".join(str(p[1]) for p in POINTS.values()),
                    "models":"gfs_global","wind_speed_unit":"ms","timezone":"GMT"}
            with urlopen(Request(url+"?"+urlencode(dict(common,**params)),headers={"User-Agent":"Sahkoennuste-research/1.0"}),timeout=100) as r:
                x=json.load(r)
            if not isinstance(x,list) or len(x)!=len(POINTS):raise ValueError("Invalid response locations")
            for (name,(lat,lon)),data in zip(POINTS.items(),x):
                if abs(data["latitude"]-lat)>.75 or abs(data["longitude"]-lon)>.75:raise ValueError(f"Location mismatch {name}")
            return x
        except Exception as e:
            if "429" in str(e):raise RuntimeError("Weather API rate limit: stop and resume later") from e
            if attempt==2:raise
            time.sleep(4*(attempt+1))

def aggregate(payload,times,suffix=""):
    t=[];w=[]
    for data in payload:
        d=pd.DataFrame(data["hourly"]);d.index=pd.DatetimeIndex(pd.to_datetime(d.pop("time"),utc=True))
        if not d.index.is_unique or not times.isin(d.index).all():raise ValueError("Incomplete time grid")
        if data["hourly_units"].get("wind_speed_100m"+suffix)!="m/s":raise ValueError("Unexpected wind units")
        d=d.reindex(times)
        t.append(d["temperature_2m"+suffix].to_numpy(dtype=float))
        w.append(d["wind_speed_100m"+suffix].to_numpy(dtype=float))
    t,w=np.array(t).T,np.array(w).T
    # Deliberately coarse site proxies, not actual measured generation or MW.
    if np.isfinite(w).any() and (np.nanmin(w)<0 or np.nanmax(w)>80):raise ValueError("Invalid wind")
    power=np.clip((w**3-27)/(1728-27),0,1);power[w>25]=0
    return pd.DataFrame({
      "target":times,"nordic_heating":np.maximum(17-t,0)@np.array([.05,.08,.28,.13,.06,.10,.10,.20]),
      "se_north_wind":power[:,:2].mean(axis=1),"se_south_wind":power[:,2:4].mean(axis=1),
      "no_wind":power[:,4:7].mean(axis=1),"dk_wind":power[:,7]})

def write(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp");df.to_csv(tmp,index=False,compression="gzip",float_format="%.5f");tmp.replace(path)

def exact(issue,cache=CACHE):
    issue=str(pd.Timestamp(issue).date());p=Path(cache)/f"{issue}.csv.gz"
    if p.exists():return read_exact(p,issue)
    x=request(EXACT,{"hourly":",".join(VARIABLES),"forecast_days":16,"run":issue+"T00:00"})
    for d in x:
        if pd.Timestamp(d["hourly"]["time"][0],tz="UTC")!=pd.Timestamp(issue,tz="UTC"):raise ValueError("Wrong run start")
    df=aggregate(x,expected_targets(issue))
    if not np.isfinite(df[FEATURES].to_numpy()).all():raise ValueError("Nonfinite exact forecast")
    write(df,p);return df

def read_exact(p,issue):
    df=pd.read_csv(p);df["target"]=pd.to_datetime(df.target,utc=True)
    if list(df.columns)!=["target"]+FEATURES or not pd.DatetimeIndex(df.target).equals(expected_targets(issue)) or not np.isfinite(df[FEATURES].to_numpy()).all():raise ValueError("Bad exact cache")
    return df

def prior_chunk(start,end,cache=CACHE):
    p=Path(cache)/"prior"/f"{start.date()}_{end.date()}.csv.gz"
    if p.exists():return
    offsets=range(2,8)
    x=request(PRIOR,{"hourly":",".join(f"{v}_previous_day{d}" for d in offsets for v in VARIABLES),
      "start_date":str(start.date()),"end_date":str(end.date())})
    times=pd.date_range(start.tz_localize("UTC"),end.tz_localize("UTC")+pd.Timedelta(days=1),freq="h",inclusive="left")
    frames=[]
    for d in offsets:
        df=aggregate(x,times,f"_previous_day{d}")
        # A full extra day buffer. Older fixed-lead forecasts are training only.
        df["origin"]=df.target.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()-pd.Timedelta(days=d-1)
        frames.append(df.dropna())
    out=pd.concat(frames,ignore_index=True)
    if out.empty:raise ValueError("Empty prior archive")
    write(out,p)

def seed_cache(cache=CACHE,bootstrap=BOOTSTRAP):
    cache=Path(cache);loaded=0
    for p in sorted(Path(bootstrap).glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            for i in z.infolist():
                name=i.filename
                if not re.fullmatch(r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}[.]csv[.]gz|prior/[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}-[0-9]{2}-[0-9]{2}[.]csv[.]gz)",name) or i.file_size>2_000_000:raise ValueError("Invalid Nordic seed entry")
                target=cache/name
                if target.exists():continue
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp=target.with_name(target.name+".tmp");tmp.write_bytes(z.read(i));tmp.replace(target);loaded+=1
    print("Seeded Nordic weather archive",loaded,flush=True)
    return loaded

def collect(start,end,cache=CACHE,workers=4,with_prior=True):
    cache=Path(cache);seed_cache(cache)
    missing=[d for d in pd.date_range(start,end) if str(d.date())!="2026-06-11" and not (cache/f"{d.date()}.csv.gz").exists()]
    print("Nordic exact weather:",len(missing),"new origins",flush=True)
    fail=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(exact,d,cache):d for d in missing}
        for n,f in enumerate(as_completed(futures),1):
            try:f.result()
            except Exception as e:
                fail.append(str(futures[f].date()));print("Failed",futures[f].date(),e,flush=True)
                if "rate limit" in str(e):
                    for pending in futures:pending.cancel()
                    raise
            if n%10==0 or n==len(missing):print("Nordic exact",n,"/",len(missing),"failures",len(fail),flush=True)
    if fail:
        # The base GFS archive also lacks this corrupted run. Never substitute actual weather.
        if set(fail)!={"2026-06-11"}:raise RuntimeError("Incomplete Nordic exact data. Re-run to recover missing dates.")
        print("Excluded unavailable 2026-06-11 exact run (also absent from Finnish archive).",flush=True)
    if with_prior:collect_prior(cache)

def collect_prior(cache=CACHE,delay=0):
    start=pd.Timestamp(START);end=pd.Timestamp(END)
    while start<=end:
        stop=min(start+pd.Timedelta(days=59),end)
        p=Path(cache)/"prior"/f"{start.date()}_{stop.date()}.csv.gz"
        if not p.exists():
            prior_chunk(start,stop,cache);print("Nordic older training archive",start.date(),stop.date(),flush=True)
            time.sleep(delay)
        start=stop+pd.Timedelta(days=1)

def load(cache=CACHE):
    parts=[]
    for p in sorted(Path(cache).glob("????-??-??.csv.gz")):
        d=read_exact(p,p.name[:10]);d["origin"]=pd.Timestamp(p.name[:10]);d["exact_run"]=1;parts.append(d)
    for p in sorted((Path(cache)/"prior").glob("*.csv.gz")):
        d=pd.read_csv(p);d["target"]=pd.to_datetime(d.target,utc=True);d["origin"]=pd.to_datetime(d.origin)
        d=d[d.origin<pd.Timestamp(FIRST_RUN)];d["exact_run"]=0;parts.append(d)
    if not parts:raise ValueError("No Nordic weather")
    out=pd.concat(parts,ignore_index=True)
    if out.duplicated(["origin","target"]).any():raise ValueError("Duplicate Nordic data keys")
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--start",default=FIRST_RUN);p.add_argument("--end",default=str(latest_issue()))
    p.add_argument("--cache",default=str(CACHE));p.add_argument("--workers",type=int,default=4);p.add_argument("--no-prior",action="store_true");p.add_argument("--prior-only",action="store_true")
    a=p.parse_args()
    if a.prior_only:collect_prior(a.cache,delay=15)
    else:collect(a.start,a.end,a.cache,a.workers,not a.no_prior)
