"""Archived GFS regional wind features for research (Open-Meteo / NOAA, CC BY 4.0).
Cache only original forecasts, exact 00 UTC runs or conservative fixed-offset
training approximations. Noncommercial research API. No realized weather.
"""
import argparse,json,time,threading,hashlib,re,zipfile,shutil
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import numpy as np
import pandas as pd
from collect_gfs_runs import TZ,FIRST_RUN

# Representative wind-fleet weather locations, not turbine coordinates. Assign
# every municipality in the existing historical spatial-weight file to a region.
REGIONS={
 'pori':(61.49,21.80,['Pori','Kankaanpaa']),
 'kristiinankaupunki':(62.27,21.38,['Kristiinankaupunki','Narpio','Korsnas']),
 'kauhajoki':(62.42,22.18,['Kauhajoki','Teuva']),
 'vaasa':(63.10,21.62,['Vaasa','Maalahti','Voyri','Uusikaarlepyy']),
 'kannus':(63.90,23.90,['Kannus','Kokkola']),
 'kalajoki':(64.26,23.95,['Kalajoki','Pyhajoki']),
 'siikajoki':(64.82,24.76,['Raahe','Siikajoki','Siikalatva']),
 'pyhajarvi':(63.68,25.98,['Pyhajarvi','Nivala','Haapavesi','Ylivieska']),
 'vaala':(64.56,26.83,['Vaala','Pudasjarvi']),
 'simo':(65.66,25.06,['Ii','Simo','Kemi','Tervola']),
 'sodankyla':(67.42,26.59,['Sodankyla']),
}
VARIABLES=['wind_speed_100m','temperature_2m','relative_humidity_2m']
REGION_COLS=[f'{r}_{v}' for r in REGIONS for v in ('wind','temp','rh')]
CACHE=Path('regional_wind_cache')
BOOTSTRAP=Path('history/regional_wind_bootstrap')
START='2024-01-08'; END='2026-04-10'
EXACT='https://single-runs-api.open-meteo.com/v1/forecast'
PRIOR='https://previous-runs-api.open-meteo.com/v1/forecast'
_lock=threading.Lock();_next=0.;_stop=threading.Event()


def expected(issue):
    start=pd.Timestamp(issue).tz_localize(TZ).normalize()
    return pd.date_range(start+pd.DateOffset(days=1),start+pd.DateOffset(days=6),freq='h',inclusive='left').tz_convert('UTC')


def request(url,params):
    global _next
    common={'latitude':','.join(str(r[0]) for r in REGIONS.values()),'longitude':','.join(str(r[1]) for r in REGIONS.values()),
        'models':'gfs_global','wind_speed_unit':'ms','timezone':'GMT'}
    for i in range(3):
        if _stop.is_set():raise RuntimeError('Stopped after rate limit')
        with _lock:
            delay=max(0,_next-time.monotonic());_next=max(_next,time.monotonic())+1.55
        time.sleep(delay)
        if _stop.is_set():raise RuntimeError('Stopped after rate limit')
        try:
            with urlopen(Request(url+'?'+urlencode(dict(common,**params)),headers={'User-Agent':'Sahkoennuste-research/1.0'}),timeout=100) as resp:x=json.load(resp)
            if not isinstance(x,list) or len(x)!=len(REGIONS):raise ValueError('Wrong regional location count')
            for (name,(lat,lon,_)),d in zip(REGIONS.items(),x):
                if abs(d['latitude']-lat)>.75 or abs(d['longitude']-lon)>.75:raise ValueError(f'Location mismatch {name}')
            return x
        except Exception as e:
            if '429' in str(e):_stop.set();raise RuntimeError('Rate limit; stop and resume later') from e
            if i==2:raise
            time.sleep(3*(i+1))


def parse(payload,times,suffix=''):
    out=pd.DataFrame({'target':times})
    for name,d in zip(REGIONS,payload):
        h=pd.DataFrame(d['hourly']);h.index=pd.DatetimeIndex(pd.to_datetime(h.pop('time'),utc=True))
        if not h.index.is_unique or not times.isin(h.index).all():raise ValueError('Missing regional forecast times')
        if d['hourly_units'][VARIABLES[0]+suffix]!='m/s' or d['hourly_units'][VARIABLES[2]+suffix]!='%':raise ValueError('Wrong regional units')
        h=h.reindex(times)
        for var,short in zip(VARIABLES,('wind','temp','rh')):
            out[f'{name}_{short}']=h[var+suffix].to_numpy(dtype=float)
        w=out[f'{name}_wind'];rh=out[f'{name}_rh']
        if ((w<0)|(w>80)|(rh<0)|(rh>100)).any():raise ValueError('Nonphysical regional weather')
    return out


def write(d,p):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');d.to_csv(tmp,index=False,compression='gzip',float_format='%.4f');tmp.replace(p)


def exact(origin,cache):
    origin=str(pd.Timestamp(origin).date());p=cache/f'{origin}.csv.gz'
    if p.exists():return
    x=request(EXACT,{'hourly':','.join(VARIABLES),'forecast_days':7,'run':origin+'T00:00'})
    if any(pd.Timestamp(d['hourly']['time'][0],tz='UTC')!=pd.Timestamp(origin,tz='UTC') for d in x):raise ValueError('Wrong run')
    d=parse(x,expected(origin))
    if not np.isfinite(d[REGION_COLS]).all().all():raise ValueError('Incomplete exact regional weather')
    write(d,p)


def prior(start,end,cache):
    p=cache/'prior'/f'{start.date()}_{end.date()}.csv.gz'
    if p.exists():return
    # Previous-day2..6 used as conservative training-only lead1..5.
    offsets=range(2,7)
    x=request(PRIOR,{'hourly':','.join(f'{v}_previous_day{d}' for d in offsets for v in VARIABLES),'start_date':str(start.date()),'end_date':str(end.date())})
    times=pd.date_range(start.tz_localize('UTC'),end.tz_localize('UTC')+pd.Timedelta(days=1),freq='h',inclusive='left')
    parts=[]
    for d in offsets:
        q=parse(x,times,f'_previous_day{d}');q['origin']=q.target.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()-pd.Timedelta(days=d-1)
        parts.append(q.dropna(subset=REGION_COLS))
    y=pd.concat(parts,ignore_index=True);y=y.loc[y.origin<pd.Timestamp(FIRST_RUN)]
    if y.empty:raise ValueError('Missing older regional forecast')
    write(y,p)



def restore_bootstrap(cache=CACHE,bootstrap=BOOTSTRAP):
    """Restore only verified weather snapshots; no arbitrary ZIP extraction."""
    cache=Path(cache);bootstrap=Path(bootstrap);manifest=bootstrap/'manifest.json'
    if not manifest.exists():return
    meta=json.loads(manifest.read_text());cache.mkdir(parents=True,exist_ok=True)
    for name,info in meta['files'].items():
        if not re.fullmatch(r'(exact-\d{4}-\d{2}\.zip|prior-\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}\.csv\.gz)',name):raise ValueError('Unsafe bootstrap path')
        p=bootstrap/name
        if p.stat().st_size!=info['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=info['sha256']:raise ValueError('Weather archive checksum mismatch')
        if name.startswith('exact-'):
            with zipfile.ZipFile(p) as z:
                for member in z.namelist():
                    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}\.csv\.gz',member) or member[:7]!=name[6:13]:raise ValueError('Unsafe weather ZIP member')
                    dest=cache/member
                    if not dest.exists():dest.write_bytes(z.read(member))
        else:
            dest=cache/'prior'/name[6:];dest.parent.mkdir(exist_ok=True)
            if not dest.exists():shutil.copyfile(p,dest)


def collect(cache,start,end,with_prior=True,workers=6):
    cache=Path(cache);restore_bootstrap(cache);missing=[d for d in pd.date_range(start,end) if not (cache/f'{d.date()}.csv.gz').exists() and str(d.date())!='2026-06-11']
    print('Exact regional runs needed',len(missing),flush=True)
    fail=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(exact,d,cache):d for d in missing}
        for i,f in enumerate(as_completed(tasks),1):
            try:f.result()
            except Exception as e:
                fail.append(str(tasks[f].date()));print('Failed',tasks[f].date(),e,flush=True)
                if _stop.is_set():
                    for q in tasks:q.cancel()
                    raise RuntimeError('Stopped at API limit') from e
            if i%10==0 or i==len(tasks):print('Exact regional progress',i,'/',len(tasks),'failed',len(fail),flush=True)
    if fail:raise RuntimeError(f'Missing exact regional dates: {fail}')
    if with_prior:
        start=pd.Timestamp(START);end=pd.Timestamp(END)
        while start<=end:
            stop=min(start+pd.Timedelta(days=59),end);prior(start,stop,cache);print('Prior regional',start.date(),stop.date(),flush=True)
            start=stop+pd.Timedelta(days=1)
            time.sleep(1.5)


def load(cache=CACHE):
    restore_bootstrap(cache)
    parts=[]
    for p in sorted(Path(cache).glob('????-??-??.csv.gz')):
        d=pd.read_csv(p);d['origin']=pd.Timestamp(p.name[:10]);d['exact_run']=1;d['target']=pd.to_datetime(d.target,utc=True)
        if not pd.DatetimeIndex(d.target).equals(expected(d.origin.iloc[0])):raise ValueError('Incomplete run cache')
        parts.append(d)
    for p in sorted((Path(cache)/'prior').glob('*.csv.gz')):
        d=pd.read_csv(p);d['origin']=pd.to_datetime(d.origin);d['target']=pd.to_datetime(d.target,utc=True);d['exact_run']=0;parts.append(d[d.origin<pd.Timestamp(FIRST_RUN)])
    if not parts:raise ValueError('No regional archive')
    d=pd.concat(parts,ignore_index=True)
    if d.duplicated(['origin','target']).any() or not np.isfinite(d[REGION_COLS]).all().all():raise ValueError('Invalid regional data')
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start',default=FIRST_RUN);p.add_argument('--end',required=True);p.add_argument('--cache',default=str(CACHE));p.add_argument('--no-prior',action='store_true');a=p.parse_args();collect(a.cache,a.start,a.end,not a.no_prior)
