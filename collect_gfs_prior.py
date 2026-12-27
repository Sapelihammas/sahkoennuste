"""Conservative fixed-lead forecasts for training years before exact GFS runs.
Existing archive covers previous_day2..5; fetch previous_day6..7 in chunks.
These are never used as evaluation or live predictions. Each simulated issue
uses at least one full extra day of lead, so even late target hours predate it.
"""
import argparse,json,time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import pandas as pd
import numpy as np
from collect_gfs_runs import CITIES,VARIABLES, TEMP_WEIGHTS,WIND_WEIGHTS,TZ,FIRST_RUN

PRIOR=Path("weather_run_cache/prior")
URL="https://previous-runs-api.open-meteo.com/v1/forecast"
START="2024-01-08"
END="2026-04-10"


def aggregate_weather(t,w,s):
    t,w,s=np.asarray(t,dtype=float),np.asarray(w,dtype=float),np.asarray(s,dtype=float)
    power=np.clip((w**3-3**3)/(12**3-3**3),0,1)
    power[w>25]=0
    return {"temp":t@TEMP_WEIGHTS,"heating":np.maximum(17-t,0)@TEMP_WEIGHTS,
            "wind":w@WIND_WEIGHTS,"wind_proxy":power@WIND_WEIGHTS,
            "coastal_wind":w[:,2:4].mean(axis=1),"solar":s@TEMP_WEIGHTS,
            "wind_spread":w.std(axis=1)}


def download_chunk(start,end,path):
    cols=[f"{v}_previous_day{d}" for d in (6,7) for v in VARIABLES]
    params={"latitude":",".join(str(v[0]) for v in CITIES.values()),
            "longitude":",".join(str(v[1]) for v in CITIES.values()),
            "hourly":",".join(cols),"models":"gfs_global","wind_speed_unit":"ms",
            "timezone":"GMT","start_date":str(start.date()),"end_date":str(end.date())}
    for attempt in range(3):
        try:
            with urlopen(Request(URL+"?"+urlencode(params),headers={"User-Agent":"Sahkoennuste/1.0"}),timeout=120) as r:
                x=json.load(r)
            if not isinstance(x,list) or len(x)!=5:raise ValueError("Invalid archive response")
            frames=[]
            for (city,(lat,lon)),data in zip(CITIES.items(),x):
                if abs(data["latitude"]-lat)>.75 or abs(data["longitude"]-lon)>.75:
                    raise ValueError(f"Wrong archive location for {city}")
                df=pd.DataFrame(data["hourly"]);df["city"]=city
                if data["hourly_units"].get("wind_speed_100m_previous_day6")!="m/s":raise ValueError("Wrong wind unit")
                frames.append(df)
            df=pd.concat(frames,ignore_index=True)
            out=convert_prior(df.rename(columns={"time":"startTime"}),[6,7])
            if out.empty:raise ValueError("Empty previous forecast archive")
            tmp=path.with_name(path.name+".tmp")
            out.to_csv(tmp,index=False,compression="gzip",float_format="%.5f")
            tmp.replace(path)
            return
        except Exception as e:
            if attempt==2:raise
            print(f"Prior archive retry: {e}",flush=True);time.sleep(10*(attempt+1))


def convert_prior(raw,days):
    raw=raw.copy()
    raw["target"]=pd.to_datetime(raw.startTime,utc=True,format="mixed")
    raw["city"]=raw.city.str.lower()
    frames=[]
    for offset in days:
        dfs=[]
        for v in VARIABLES:
            # Missing city values must remain missing (not imputed from actual weather).
            wide=raw.pivot_table(index="target",columns="city",values=f"{v}_previous_day{offset}").reindex(columns=list(CITIES))
            dfs.append(wide)
        times=dfs[0].index
        lead=offset-1
        data=pd.DataFrame(aggregate_weather(*[d.reindex(times).to_numpy() for d in dfs]),index=times)
        data["target"]=times
        data["lead"]=lead
        # Treat these as forecasts issued the preceding calendar day relative to
        # fixed lead; the +24h offset leaves an availability buffer.
        data["origin"]=times.tz_convert(TZ).tz_localize(None).normalize()-pd.Timedelta(days=lead)
        frames.append(data.reset_index(drop=True).dropna())
    return pd.concat(frames,ignore_index=True)


def collect_prior(path=PRIOR):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    start=pd.Timestamp(START);end=pd.Timestamp(END)
    while start<=end:
        stop=min(start+pd.Timedelta(days=89),end)
        target=path/f"prior-{start.date()}-{stop.date()}.csv.gz"
        if not target.exists():
            download_chunk(start,stop,target)
            print("Prior weather",start.date(),stop.date(),flush=True)
            time.sleep(2)
        start=stop+pd.Timedelta(days=1)


def load_prior(history=Path("history/weather_forecasts.csv"),cache=PRIOR):
    cols=["startTime","city"]+[f"{v}_previous_day{d}" for d in (2,3,4,5) for v in VARIABLES]
    raw=pd.read_csv(history,usecols=cols)
    raw=raw[pd.to_datetime(raw.startTime,utc=True,format="mixed")<pd.Timestamp(END,tz="UTC")+pd.Timedelta(days=1)]
    parts=[convert_prior(raw,[2,3,4,5])]
    for p in sorted(Path(cache).glob("prior-*.csv.gz")):
        d=pd.read_csv(p)
        d["origin"]=pd.to_datetime(d.origin);d["target"]=pd.to_datetime(d.target,utc=True)
        parts.append(d)
    prior=pd.concat(parts,ignore_index=True)
    prior=prior[prior.origin<pd.Timestamp(FIRST_RUN)]
    prior["exact_run"]=0
    return prior.sort_values(["origin","target"]).drop_duplicates(["origin","target"])


if __name__=="__main__":
    collect_prior()
