"""Original ECMWF IFS 00 UTC forecast archives for wind research.
Open-Meteo / ECMWF (CC BY 4.0); noncommercial API research. No actual weather.
Historical sampling is predeclared Mon/Wed/Fri, not selected by outcomes.
"""
import argparse,json,time,threading,zipfile,hashlib,re
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import pandas as pd
from collect_gfs_runs import URL,CITIES,VARIABLES,parse_run,read_cached

CACHE=Path('ecmwf_wind_cache');BOOTSTRAP=Path('history/ecmwf_wind_bootstrap');MODEL='ecmwf_ifs'
_lock=threading.Lock();_next=0.;_stop=threading.Event()


def restore(cache=CACHE,bootstrap=BOOTSTRAP):
    cache=Path(cache);bootstrap=Path(bootstrap);man=bootstrap/'manifest.json'
    if not man.exists():return
    cache.mkdir(parents=True,exist_ok=True)
    for name,meta in json.loads(man.read_text())['files'].items():
        if not re.fullmatch(r'ecmwf-\d{4}-\d{2}\.zip',name):raise ValueError('Unsafe archive name')
        p=bootstrap/name
        if p.stat().st_size!=meta['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('ECMWF archive checksum mismatch')
        with zipfile.ZipFile(p) as z:
            for i in z.infolist():
                if not re.fullmatch(r'\d{4}-\d{2}-\d{2}\.csv\.gz',i.filename) or i.filename[:7]!=name[6:13] or i.file_size>2_000_000:raise ValueError('Unsafe ECMWF archive member')
                dest=cache/i.filename
                if not dest.exists():dest.write_bytes(z.read(i))


def fetch_run(origin,cache=CACHE):
    global _next
    origin=str(pd.Timestamp(origin).date());cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);p=cache/f'{origin}.csv.gz'
    if p.exists():return read_cached(p,origin)
    params={'latitude':','.join(str(v[0]) for v in CITIES.values()),'longitude':','.join(str(v[1]) for v in CITIES.values()),
        'hourly':','.join(VARIABLES),'models':MODEL,'wind_speed_unit':'ms','timezone':'GMT','forecast_days':15,'run':origin+'T00:00'}
    for i in range(3):
        if _stop.is_set():raise RuntimeError('Stopped at API limit')
        with _lock:
            delay=max(0,_next-time.monotonic());_next=max(_next,time.monotonic())+1.15
        time.sleep(delay)
        try:
            with urlopen(Request(URL+'?'+urlencode(params),headers={'User-Agent':'Sahkoennuste-research/1.0'}),timeout=90) as r:x=json.load(r)
            d=parse_run(x,origin);tmp=p.with_name(p.name+'.tmp');d.to_csv(tmp,index=False,compression='gzip',float_format='%.5f');tmp.replace(p);return d
        except Exception as e:
            if '429' in str(e):_stop.set();raise RuntimeError('ECMWF API rate limit; resume later') from e
            if i==2:raise
            time.sleep(3*(i+1))


def schedule(start,end):return [d for d in pd.date_range(start,end) if d.weekday() in (0,2,4)]


def collect(start,end,cache=CACHE,workers=6):
    restore(cache);cache=Path(cache);origins=schedule(start,end);missing=[d for d in origins if not (cache/f'{d.date()}.csv.gz').exists()]
    print('ECMWF original archives needed',len(missing),flush=True);fail=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(fetch_run,d,cache):d for d in missing}
        for n,f in enumerate(as_completed(tasks),1):
            try:f.result()
            except Exception as e:
                fail.append(str(tasks[f].date()));print('ECMWF missing',tasks[f].date(),e,flush=True)
                if _stop.is_set():
                    for q in tasks:q.cancel()
                    raise RuntimeError('Stopped at API limit') from e
            if n%10==0 or n==len(tasks):print('ECMWF progress',n,'/',len(tasks),'missing',len(fail),flush=True)
    if len(fail)>max(1,.10*len(origins)):raise RuntimeError(f'Too many unavailable ECMWF vintages: {len(fail)}')
    return fail


def load(cache=CACHE):
    restore(cache);parts=[]
    for p in sorted(Path(cache).glob('????-??-??.csv.gz')):
        origin=p.name[:10];d=read_cached(p,origin);d['origin']=pd.Timestamp(origin);d['exact_run']=1;parts.append(d)
    if not parts:raise ValueError('Missing ECMWF archives')
    out=pd.concat(parts,ignore_index=True)
    if out.duplicated(['origin','target']).any():raise ValueError('Duplicate ECMWF archive')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start',default='2026-04-04');p.add_argument('--end',required=True);p.add_argument('--one',action='store_true');a=p.parse_args()
    if a.one:restore();fetch_run(a.end)
    else:collect(a.start,a.end)
