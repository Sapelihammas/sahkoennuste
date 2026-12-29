"""Public eSett Open Data settlement volumes; private research storage.
Source: https://opendata.esett.com/; terms https://opendata.esett.com/terms.
Use hourly UTC aggregations of MWh. Not an original vintage archive.
"""
import argparse,concurrent.futures,gzip,json,time,urllib.request,urllib.parse,urllib.error
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path('experiments/esett_private')
BASE='https://api.opendata.esett.com'
GROUPS={'se_north':{'SE1':'10Y1001A1001A44P','SE2':'10Y1001A1001A45N'},
        'se_south':{'SE3':'10Y1001A1001A46L','SE4':'10Y1001A1001A47J'}}
KIND={'load':'EXP15','production':'EXP16'}
GEN_COLS=['hydro','nuclear','solar','thermal','wind','windOffshore','energyStorage','other']
LOAD_COLS=['flex','metered','profiled']

def fmt(t):
    return pd.Timestamp(t).tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%S.000Z')

def api(group,kind,start,stop):
    args=[('start',fmt(start)),('end',fmt(stop)),('resolution','hour')]+[('mba',c) for c in GROUPS[group].values()]
    u=BASE+'/'+KIND[kind]+'/Aggregate?'+urllib.parse.urlencode(args)
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'Accept':'application/json','User-Agent':'sahkoennuste research/1.0'}),timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code==429:
                raise RuntimeError('eSett rate limit reached; stop rather than retry') from e
            if 400<=e.code<500 or i==2:raise
            time.sleep(3*(i+1))
        except (TimeoutError,urllib.error.URLError):
            if i==2:raise
            time.sleep(3*(i+1))

def validate(data,group,kind,start,stop):
    if not isinstance(data,list) or not data:raise ValueError('Empty eSett response')
    d=pd.DataFrame(data)
    if not d.mba.map(lambda s:set(s.split(','))==set(GROUPS[group])).all():raise ValueError('Wrong aggregation area')
    d['target']=pd.to_datetime(d.timestampUTC,utc=True,format='mixed')
    # API end is exclusive (hourly aggregate).
    if d.target.duplicated().any() or not (d.target==d.target.dt.floor('h')).all() or not d.target.between(start,stop,inclusive='left').all():raise ValueError('Invalid eSett UTC hour grid')
    pieces=GEN_COLS if kind=='production' else LOAD_COLS
    cols=['total',*pieces]
    d[cols]=d[cols].apply(pd.to_numeric,errors='coerce')
    # Exclude null or obviously corrupted observations, do not impute labels.
    good=np.isfinite(d[cols]).all(axis=1)&(d.total-d[pieces].sum(axis=1)).abs().le(.1)
    if kind=='production':good&=d.total.between(0,35000)&d.wind.ge(0)&d.windOffshore.ge(0)
    else:good&=d.total.between(-35000,0)
    d=d[good].copy()
    if kind=='load':d['load_mw']=-d.total;cols=['load_mw']
    else:
        d['gen_mw']=d.total;d['wind_mw']=d.wind+d.windOffshore
        d['nonwind_mw']=d.gen_mw-d.wind_mw;cols=['gen_mw','wind_mw','nonwind_mw']
    return d[['target',*cols]].sort_values('target').reset_index(drop=True)

def chunk(group,kind,start,stop,root=ROOT):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    p=root/f'{group}_{kind}_{start:%Y%m%d}_{stop:%Y%m%d}.json.gz'
    if p.exists():data=json.loads(gzip.decompress(p.read_bytes()))['data']
    else:
        data=api(group,kind,start,stop);validated=validate(data,group,kind,start,stop)
        tmp=p.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(json.dumps({'retrieved_at':pd.Timestamp.now(tz='UTC').isoformat(),'data':data},separators=(',',':')).encode()))
        tmp.replace(p)
        return validated
    return validate(data,group,kind,start,stop)

def load_cached(root=ROOT):
    root=Path(root);chunks={}
    for group in GROUPS:
        for kind in KIND:
            frames=[]
            for p in sorted(root.glob(f'{group}_{kind}_*.json.gz')):
                a,b=p.name.split('_')[-2:];b=b.split('.')[0]
                start=pd.to_datetime(a,format='%Y%m%d',utc=True);stop=pd.to_datetime(b,format='%Y%m%d',utc=True)
                frames.append(validate(json.loads(gzip.decompress(p.read_bytes()))['data'],group,kind,start,stop))
            if not frames:raise ValueError(f'No {group} {kind} available')
            d=pd.concat(frames,ignore_index=True)
            if d.target.duplicated().any():raise ValueError('Overlapping raw cache ranges')
            chunks[group,kind]=d
    all_groups=[]
    for group in GROUPS:
        d=chunks[group,'load'].merge(chunks[group,'production'],on='target',validate='one_to_one')
        d['surplus_mw']=d.gen_mw-d.load_mw
        d=d.rename(columns={c:f'{group}_{c}' for c in d.columns if c!='target'})
        all_groups.append(d)
    return all_groups[0].merge(all_groups[1],on='target',validate='one_to_one').sort_values('target')

def collect(start,stop,root=ROOT,workers=2):
    start=pd.Timestamp(start);stop=pd.Timestamp(stop)
    if start.tzinfo is None or stop.tzinfo is None or not start<stop or start!=start.normalize() or stop!=stop.normalize():raise ValueError('Require increasing UTC day boundaries')
    edges=list(pd.date_range(start,stop,freq='QS',inclusive='left'))
    if not edges or edges[0]!=start:edges=[start]+edges
    edges.append(stop);tasks=[(g,k,a,b) for a,b in zip(edges[:-1],edges[1:]) for g in GROUPS for k in KIND]
    def run(x):
        g,k,a,b=x;d=chunk(g,k,a,b,root)
        print(g,k,a.date(),b.date(),len(d),'/',int((b-a)/pd.Timedelta(hours=1)),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as p:list(p.map(run,tasks))
    d=load_cached(root);d.to_csv(Path(root)/'sweden_hourly.csv',index=False)
    print('Combined complete hours',len(d),'from',d.target.min(),'to',d.target.max(),flush=True)
    return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start',required=True);p.add_argument('--stop',required=True);p.add_argument('--root',default=str(ROOT));a=p.parse_args()
    collect(a.start,a.stop,a.root)
