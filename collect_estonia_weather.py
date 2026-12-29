"""Non-commercial archived 00 UTC GFS and older conservative forecast proxies.
Source Open-Meteo / NOAA GFS (CC BY 4.0); not measured future weather.
"""
import argparse,concurrent.futures,json,threading,time,urllib.request,urllib.parse,urllib.error
from pathlib import Path
import numpy as np
import pandas as pd
from collect_gfs_runs import TZ,FIRST_RUN,expected_targets
from collect_gfs_prior import START,END

CACHE=Path('estonia_weather_cache')
POINTS={'tallinn':(59.437,24.754),'saaremaa':(58.253,22.486),'parnu':(58.385,24.497),'tartu':(58.378,26.729)}
TEMP_W=np.array([.50,.06,.15,.29]);WIND_W=np.array([.30,.38,.22,.10])
VARIABLES=['temperature_2m','wind_speed_100m','shortwave_radiation']
FEATURES=['ee_temp','ee_heating','ee_wind_power_proxy','ee_wind_spread','ee_solar']
EXACT='https://single-runs-api.open-meteo.com/v1/forecast';PRIOR='https://previous-runs-api.open-meteo.com/v1/forecast'
_lock=threading.Lock();_next=0.

def request(endpoint,params):
    global _next
    for i in range(3):
        try:
            with _lock:
                pause=max(0,_next-time.monotonic());_next=max(_next,time.monotonic())+1.05
            time.sleep(pause)
            common={'latitude':','.join(str(p[0]) for p in POINTS.values()),'longitude':','.join(str(p[1]) for p in POINTS.values()),
                    'models':'gfs_global','wind_speed_unit':'ms','timezone':'GMT'}
            u=endpoint+'?'+urllib.parse.urlencode(dict(common,**params))
            with urllib.request.urlopen(urllib.request.Request(u,headers={'Accept':'application/json','User-Agent':'sahkoennuste research/1.0'}),timeout=100) as r:j=json.load(r)
            if not isinstance(j,list) or len(j)!=len(POINTS):raise ValueError('Estonia forecast location count mismatch')
            for (name,(lat,lon)),data in zip(POINTS.items(),j):
                if abs(data['latitude']-lat)>.75 or abs(data['longitude']-lon)>.75:raise ValueError('Forecast location mismatch '+name)
            return j
        except urllib.error.HTTPError as e:
            if e.code==429:raise RuntimeError('Open-Meteo limit reached; stop and resume later') from e
            if (400<=e.code<500) or i==2:raise
            time.sleep(3*(i+1))
        except (ValueError,TimeoutError,urllib.error.URLError):
            if i==2:raise
            time.sleep(3*(i+1))

def aggregate(payload,times,suffix=''):
    values={v:[] for v in VARIABLES}
    for x in payload:
        d=pd.DataFrame(x['hourly']);d.index=pd.DatetimeIndex(pd.to_datetime(d.pop('time'),utc=True))
        if not d.index.is_unique or not times.isin(d.index).all():raise ValueError('Incomplete hour grid')
        if x['hourly_units'].get('wind_speed_100m'+suffix)!='m/s':raise ValueError('Wrong wind units')
        for v in VARIABLES:values[v].append(d[v+suffix].reindex(times).to_numpy(float))
    t,w,s=[np.array(values[v]).T for v in VARIABLES]
    if np.isfinite(w).any() and (np.nanmin(w)<0 or np.nanmax(w)>80):raise ValueError('Invalid wind speed')
    power=np.clip((w**3-3**3)/(12**3-3**3),0,1);power[w>25]=0
    return pd.DataFrame({'target':times,'ee_temp':t@TEMP_W,'ee_heating':np.maximum(17-t,0)@TEMP_W,
                         'ee_wind_power_proxy':power@WIND_W,'ee_wind_spread':w.std(axis=1),'ee_solar':s@TEMP_W})

def times_for(issue):
    t=expected_targets(issue);dates=t.tz_convert(TZ).tz_localize(None).normalize()
    return t[(dates-pd.Timestamp(issue)).days<=5]

def write(d,p):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    d.to_csv(tmp,index=False,compression='gzip',float_format='%.5f');tmp.replace(p)

def exact(issue,cache=CACHE):
    issue=str(pd.Timestamp(issue).date());p=Path(cache)/f'{issue}.csv.gz';times=times_for(issue)
    if p.exists():return read_exact(p,issue)
    x=request(EXACT,{'hourly':','.join(VARIABLES),'forecast_days':7,'run':issue+'T00:00'})
    for r in x:
        if pd.Timestamp(r['hourly']['time'][0],tz='UTC')!=pd.Timestamp(issue,tz='UTC'):raise ValueError('Wrong exact run origin')
    d=aggregate(x,times)
    if not np.isfinite(d[FEATURES]).all().all():raise ValueError('Missing exact forecast')
    write(d,p);return d

def read_exact(p,issue):
    d=pd.read_csv(p);d.target=pd.to_datetime(d.target,utc=True)
    if list(d.columns)!=['target',*FEATURES] or not pd.DatetimeIndex(d.target).equals(times_for(issue)) or not np.isfinite(d[FEATURES]).all().all():raise ValueError('Invalid cached exact run')
    return d

def prior_chunk(start,stop,cache=CACHE):
    p=Path(cache)/'prior'/f'{start:%Y%m%d}_{stop:%Y%m%d}.csv.gz'
    if p.exists():return
    offsets=range(2,7)
    j=request(PRIOR,{'hourly':','.join(f'{v}_previous_day{l}' for l in offsets for v in VARIABLES),
                     'start_date':str(start.date()),'end_date':str(stop.date())})
    t=pd.date_range(start.tz_localize('UTC'),stop.tz_localize('UTC')+pd.Timedelta(days=1),freq='h',inclusive='left')
    rows=[]
    for l in offsets:
        q=aggregate(j,t,f'_previous_day{l}');q['origin']=q.target.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()-pd.Timedelta(days=l-1)
        rows.append(q.dropna())
    d=pd.concat(rows,ignore_index=True)
    if d.empty:raise ValueError('Empty training archive')
    write(d,p);print('Estonia prior',start.date(),stop.date(),len(d),flush=True)

def collect(start,end,cache=CACHE,workers=3):
    root=Path(cache);root.mkdir(parents=True,exist_ok=True)
    # Fetch earlier fixed-offset training history before exact archives.
    a=pd.Timestamp(START);last=pd.Timestamp(END)
    while a<=last:
        b=min(a+pd.Timedelta(days=44),last);prior_chunk(a,b,root);a=b+pd.Timedelta(days=1)
    days=[d for d in pd.date_range(start,end)[::-1] if str(d.date())!='2026-06-11' and not(root/f'{d.date()}.csv.gz').exists()]
    print('Estonia exact missing',len(days),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(exact,d,root):d for d in days}
        for n,f in enumerate(concurrent.futures.as_completed(futures),1):
            try:f.result()
            except Exception as e:
                print('Failed',futures[f].date(),type(e).__name__,str(e),flush=True)
                if 'limit reached' in str(e):
                    for other in futures:other.cancel()
                    raise
            if n%10==0 or n==len(days):print('Estonia exact',n,'/',len(days),flush=True)

def load(cache=CACHE):
    root=Path(cache);out=[]
    for p in sorted(root.glob('????-??-??.csv.gz')):
        d=read_exact(p,p.name[:10]);d['origin']=pd.Timestamp(p.name[:10]);d['exact_run']=1;out.append(d)
    for p in sorted((root/'prior').glob('*.csv.gz')):
        d=pd.read_csv(p);d.target=pd.to_datetime(d.target,utc=True);d.origin=pd.to_datetime(d.origin)
        d=d[d.origin<pd.Timestamp(FIRST_RUN)].copy();d['exact_run']=0;out.append(d)
    if not out:raise ValueError('No Estonia forecasts')
    d=pd.concat(out,ignore_index=True)
    if d.duplicated(['origin','target','exact_run']).any():raise ValueError('Duplicate Estonia forecasts')
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start',default=FIRST_RUN);p.add_argument('--end',required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    collect(a.start,a.end,workers=a.workers)
