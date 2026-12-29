"""Private Elering Live power-system measurement history for research.
Source: Elering AS, https://www.elering.ee/en/power-system
https://dashboard.elering.ee/api/system/with-plan
Only real measurements are retained. The plan includes intraday changes
and must never be treated as an original day-ahead forecast.
"""
import argparse,concurrent.futures,gzip,json,time,urllib.request,urllib.parse,urllib.error
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('experiments/elering_private')
URL='https://dashboard.elering.ee/api/system/with-plan'
COLS=['production','consumption','production_renewable']
# First actual sub-hour observation in the 2024–26 Elering archive
# is 2025-11-27 11:15 UTC. The preceding 11:00 hour is the first 15m
# delivery hour; after this point a lone top-of-hour value is incomplete.
QUARTER_FROM=pd.Timestamp('2025-11-27T11:00:00Z')

def fmt(t):
    return pd.Timestamp(t).tz_convert('UTC').isoformat().replace('+00:00','Z')

def request(start,stop):
    q=urllib.parse.urlencode({'start':fmt(start),'end':fmt(stop)})
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL+'?'+q,headers={'Accept':'application/json','User-Agent':'sahkoennuste private research/1.0'}),timeout=90) as r:j=json.load(r)
            if not j.get('success') or not isinstance(j.get('data',{}).get('real'),list):raise ValueError('Missing actual measurements')
            # Drop other series immediately, including balancing plans and
            # detailed network data, which are unneeded for this research.
            return [{'timestamp':x['timestamp'],**{k:x.get(k) for k in COLS}} for x in j['data']['real']]
        except urllib.error.HTTPError as e:
            if e.code==429:raise RuntimeError('Elering rate limit; stop and resume later') from e
            if (400<=e.code<500) or i==2:raise
            time.sleep(3*(i+1))
        except (TimeoutError,urllib.error.URLError,ValueError):
            if i==2:raise
            time.sleep(3*(i+1))

def hourly(rows,start,stop):
    d=pd.DataFrame(rows)
    if d.empty:raise ValueError('Empty Elering interval')
    d['target']=pd.to_datetime(d.timestamp,unit='s',utc=True)
    if not d.target.between(start,stop,inclusive='both').all() or not (d.target==d.target.dt.floor('15min')).all():raise ValueError('Invalid UTC measurement timestamps')
    d=d[(d.target>=start)&(d.target<stop)].copy()
    d[COLS]=d[COLS].apply(pd.to_numeric,errors='coerce')
    # Discard conflicting duplicate hours, but identical repeated values
    # do not cause loss of an otherwise valid interval.
    d=d.drop_duplicates(['target',*COLS]);bad=d.loc[d.target.duplicated(keep=False),'target'].dt.floor('h').unique()
    d['day']=d.target.dt.floor('D');d['minute']=d.target.dt.minute
    d['valid']=np.isfinite(d[COLS[:2]]).all(axis=1)&d.production.between(0,6000)&d.consumption.between(0,6000)
    # The API inserts null quarter-hour placeholders in the older archive.
    # After the verified measurement-cadence switch every hour must have all
    # four real quarters; never fall back to hourly on a day with null MTUs.
    if ((d.target<QUARTER_FROM)&(d.minute>0)&d.valid).any():raise ValueError('Earlier measured quarter than verified transition; review source cadence')
    d['quarter_day']=d.target>=QUARTER_FROM
    d=d[(d.quarter_day|d.minute.eq(0))&~d.target.dt.floor('h').isin(bad)].copy()
    # Renewable series is an aggregate (may include solar/hydro/biomass),
    # and is only usable if plausible against total generation.
    d['renewable_valid']=d.production_renewable.between(0,d.production+.1)
    d['hour']=d.target.dt.floor('h')
    g=d.groupby('hour')
    h=g.agg(n=('target','size'),quarter_day=('quarter_day','max'),valid=('valid','sum'),renewable_valid=('renewable_valid','sum'),
            ee_gen_mw=('production','mean'),ee_load_mw=('consumption','mean'),ee_renewable_mw=('production_renewable','mean'))
    expected=np.where(h.quarter_day,4,1)
    good=(h.n==expected)&(h.valid==expected)
    h=h[good].copy()
    h.loc[h.renewable_valid!=h.n,'ee_renewable_mw']=np.nan
    h['ee_nonrenewable_mw']=h.ee_gen_mw-h.ee_renewable_mw
    h['ee_surplus_mw']=h.ee_gen_mw-h.ee_load_mw
    return h[['ee_gen_mw','ee_load_mw','ee_renewable_mw','ee_nonrenewable_mw','ee_surplus_mw']].reset_index().rename(columns={'hour':'target'})

def chunk(start,stop,root=ROOT):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    p=root/f'measured_{start:%Y%m%d}_{stop:%Y%m%d}.json.gz'
    if p.exists():rows=json.loads(gzip.decompress(p.read_bytes()))['rows']
    else:
        rows=request(start,stop);h=hourly(rows,start,stop)
        tmp=p.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps({'retrieved_at':pd.Timestamp.now(tz='UTC').isoformat(),'rows':rows},separators=(',',':')).encode()));tmp.replace(p)
        return h
    return hourly(rows,start,stop)

def load_cached(root=ROOT):
    out=[]
    for p in sorted(Path(root).glob('measured_*.json.gz')):
        a,b=p.name.split('_')[-2:];b=b.split('.')[0]
        a=pd.to_datetime(a,format='%Y%m%d',utc=True);b=pd.to_datetime(b,format='%Y%m%d',utc=True)
        out.append(hourly(json.loads(gzip.decompress(p.read_bytes()))['rows'],a,b))
    if not out:raise ValueError('Missing private Elering archive')
    d=pd.concat(out,ignore_index=True).sort_values('target')
    if d.target.duplicated().any():raise ValueError('Duplicate hours across archives')
    return d

def collect(start,stop,root=ROOT):
    start=pd.Timestamp(start);stop=pd.Timestamp(stop)
    if start.tzinfo is None or stop.tzinfo is None or not start<stop:raise ValueError('UTC interval required')
    edges=list(pd.date_range(start,stop,freq='MS',inclusive='left'))
    if not edges or edges[0]!=start:edges=[start]+edges
    edges.append(stop)
    args=list(zip(edges[:-1],edges[1:]))
    def run(x):
        a,b=x;h=chunk(a,b,root);print('Elering',a.date(),b.date(),len(h),'/',int((b-a)/pd.Timedelta(hours=1)),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as p:list(p.map(run,args))
    d=load_cached(root);d.to_csv(Path(root)/'estonia_hourly.csv',index=False)
    print('Complete hours',len(d),'from',d.target.min(),'to',d.target.max(),'renewable availability',d.ee_renewable_mw.notna().mean(),flush=True)
    return d
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start',required=True);p.add_argument('--stop',required=True);a=p.parse_args()
    collect(a.start,a.stop)
