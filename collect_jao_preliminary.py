"""Private, non-commercial JAO Nordic capacity research.
Only the aggregate NetPosition_FI monitoring row is used; no grid element
details or raw responses are published. Retrospective response timestamps
are conservative as-of proxies, not an independently versioned archive.
"""
import argparse,concurrent.futures,gzip,hashlib,json,os,time,urllib.parse,urllib.request,urllib.error
from pathlib import Path
import numpy as np
import pandas as pd

BASE='https://publicationtool.jao.eu/nordic/api/data/'
PRIVATE=Path('experiments/jao_private')
FILTER='NetPosition_FI'
TZ='Europe/Helsinki'
ROWS='preliminary_fi_quarters.csv'
AUDIT='preliminary_collection_audit.json'

def stamp(t):
    return pd.Timestamp(t).tz_convert('UTC').isoformat().replace('+00:00','Z')

def request(endpoint,start,stop,skip=0,take=5000,filtered=True,retries=3):
    if os.environ.get("JAO_AUTOMATED_ACCESS_AUTHORIZED")!="1":
        raise PermissionError("Confirm automated API collection with JAO before enabling access")
    start=pd.Timestamp(start);stop=pd.Timestamp(stop)
    if start.tzinfo is None or stop.tzinfo is None or not start<stop:raise ValueError('Require UTC-aware time range')
    if endpoint not in ('preliminaryDomain','finalComputation','maxNetPos'):raise ValueError('Unknown endpoint')
    q={'skip':skip,'take':take,'FromUtc':stamp(start),'ToUtc':stamp(stop)}
    if filtered:q['filter']=json.dumps({'cnecName':FILTER},separators=(',',':'))
    url=BASE+endpoint+'?'+urllib.parse.urlencode(q)
    for attempt in range(retries):
        try:
            req=urllib.request.Request(url,headers={'Accept':'application/json','User-Agent':'sahkoennuste-research/1.0'})
            with urllib.request.urlopen(req,timeout=100) as r:
                body=r.read()
            j=json.loads(body)
            if j.get('rejected') or not isinstance(j.get('data'),list):raise ValueError('JAO rejected query or missing data')
            return j,body
        except Exception as e:
            if attempt==retries-1 or (isinstance(e,urllib.error.HTTPError) and 400<=e.code<500 and e.code!=429):raise
            delay=2**(attempt+1)
            if isinstance(e,urllib.error.HTTPError) and e.code==429:
                try:delay=max(delay,int(e.headers.get("Retry-After","30")))
                except ValueError:delay=max(delay,30)
            print("Retry",endpoint,stamp(start),type(e).__name__,attempt+1,flush=True);time.sleep(delay)

def fi_rows(j,start,stop):
    # The API's filter is substring, not equality: FI_FS and FI_EL are
    # virtual zones and must not be added to FI's real net position.
    d=j['data'];f=j.get('appliedFilter')
    if not isinstance(f,dict) or str(f.get('cnecName','')).lower()!=FILTER.lower():raise ValueError('Server did not confirm requested filter')
    if any(not str(x.get('cnecName','')).lower().startswith(FILTER.lower()) for x in d):raise ValueError('Unexpected response outside filter')
    out=[]
    for r in d:
        if str(r.get('cnecName','')).lower()!=FILTER.lower():continue
        t=pd.Timestamp(r['dateTimeUtc'])
        if t.tzinfo is None or not start<=t<stop or t!=t.floor('15min'):raise ValueError('Invalid MTU in filtered response')
        last=pd.Timestamp(r['lastModifiedOn'])
        if last.tzinfo is None:last=last.tz_localize('UTC')  # conservative for possible CET local timestamps
        else:last=last.tz_convert('UTC')
        lo=float(r['minFlow']);hi=float(r['maxFlow'])
        if not np.isfinite([lo,hi]).all() or not -30000<=lo<=hi<=30000:raise ValueError('Invalid aggregate min/max net position')
        out.append({'target':stamp(t),'modified_at':stamp(last),'min_net_position_mw':lo,'max_net_position_mw':hi})
    return out

def chunk(start,stop,root=PRIVATE,endpoint='preliminaryDomain'):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    name=endpoint+'_'+start.strftime('%Y%m%dT%H%M')+'_'+stop.strftime('%Y%m%dT%H%M')
    cache=root/(name+'.json.gz')
    if cache.exists():
        pack=json.loads(gzip.decompress(cache.read_bytes()))
        if pack['start']!=stamp(start) or pack['stop']!=stamp(stop) or pack['endpoint']!=endpoint:raise ValueError('Cache interval mismatch')
        pages=pack['pages'];retrieved=pack['retrieved_at']
    else:
        pages=[];skip=0;total=None
        while True:
            j,_=request(endpoint,start,stop,skip=skip)
            n=j.get('totalRowsWithFilter')
            if not isinstance(n,int) or n<0 or (total is not None and n!=total):raise ValueError('Unstable or invalid page count')
            total=n
            pages.append(j);skip+=len(j['data'])
            if skip==total:break
            if skip>total or not j['data'] or len(pages)>20:raise ValueError('Incomplete filtered pagination')
        retrieved=pd.Timestamp.now(tz='UTC').isoformat()
        pack={'endpoint':endpoint,'start':stamp(start),'stop':stamp(stop),'retrieved_at':retrieved,'pages':pages}
        # Only private cache files; no raw/grid-level data sent to GitHub.
        temp=cache.with_suffix('.tmp');temp.write_bytes(gzip.compress(json.dumps(pack,separators=(',',':')).encode(),compresslevel=5));temp.replace(cache)
    rows=[]
    for page in pages:rows.extend(fi_rows(page,start,stop))
    if len({r['target'] for r in rows})!=len(rows):raise ValueError('Duplicate real Finland net-position MTUs')
    return rows,{'start':stamp(start),'stop':stamp(stop),'rows':len(rows),'expected_quarters':int((stop-start)/pd.Timedelta(minutes=15)),
                 'retrieved_at':retrieved,'sha256':hashlib.sha256(cache.read_bytes()).hexdigest()}

def collect(start,stop,root=PRIVATE,days=2,workers=2):
    if os.environ.get('JAO_AUTOMATED_ACCESS_AUTHORIZED')!='1':
        raise PermissionError('Confirm automated API collection with JAO before enabling access')
    start=pd.Timestamp(start);stop=pd.Timestamp(stop)
    if days not in (1,2) or not 1<=workers<=3:raise ValueError('JAO API maximum 2-day ranges; limit concurrent requests to 3')
    edges=list(pd.date_range(start,stop,freq=f'{days}D',inclusive='left'))+[stop]
    args=list(zip(edges[:-1],edges[1:]))[::-1];out=[];audits=[];bad=[]
    def task(pair):
        a,b=pair
        try:return chunk(a,b,root)
        except Exception as e:return None,{'start':stamp(a),'stop':stamp(b),'error':str(e)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for rows,a in pool.map(task,args):
            if rows is None:bad.append(a);print('Failed',a,flush=True)
            else:out.extend(rows);audits.append(a);print('JAO',a['start'],a['rows'],'/',a['expected_quarters'],flush=True)
    d=pd.DataFrame(out,columns=['target','modified_at','min_net_position_mw','max_net_position_mw']).sort_values('target')
    if d.target.duplicated().any():raise ValueError('Duplicate timestamps across chunks')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    d.to_csv(root/ROWS,index=False)
    report={'source':BASE+'preliminaryDomain','filter':FILTER,'start':stamp(start),'stop':stamp(stop),'rows':len(d),'expected_quarters':int((stop-start)/pd.Timedelta(minutes=15)),'successful_chunks':len(audits),'failed_chunks':len(bad),'chunks':audits,'failures':bad,
            'note':'Retrospective latest values; row lastModifiedOn used as conservative proxy; not original archived versions. Private non-commercial research.'}
    (root/AUDIT).write_text(json.dumps(report,indent=2)+'\n')
    print('Collected',len(d),'quarter-hours, failed chunks',len(bad),flush=True)
    return report

def hour_features(quarters):
    q=quarters.copy();q['target']=pd.to_datetime(q.target,utc=True,format='mixed');q['modified_at']=pd.to_datetime(q.modified_at,utc=True,format='mixed')
    if q.target.duplicated().any() or not (q.target==q.target.dt.floor('15min')).all():raise ValueError('Ambiguous quarter-hour grid')
    loc=q.target.dt.tz_convert(TZ);q['date']=loc.dt.tz_localize(None).dt.normalize();q['origin']=q.date-pd.Timedelta(days=1)
    q['issue']=q.origin.dt.tz_localize('UTC')+pd.Timedelta(hours=8)
    q['eligible']=(q.modified_at<=q.issue)&(q.modified_at>=q.issue-pd.Timedelta(days=3))
    q['import_mw']=(-q.min_net_position_mw).clip(lower=0);q['export_mw']=q.max_net_position_mw.clip(lower=0)
    q['hour']=q.target.dt.floor('h')
    # An entire hour is unavailable if one of its four quarters is missing or
    # revised after issue. No imputation or substitution of final capacity.
    g=q.groupby(['origin','date','hour']);h=g.agg(quarters=('target','size'),eligible=('eligible','sum'),fb_import_max_mw=('import_mw','mean'),
            fb_import_min_quarter_mw=('import_mw','min'),fb_export_max_mw=('export_mw','mean'),fb_net_position_min_mw=('min_net_position_mw','mean')).reset_index().rename(columns={'hour':'target'})
    h=h[(h.quarters==4)&(h.eligible==4)].copy()
    h['lead']=1
    return h,{'raw_quarters':len(q),'eligible_quarters':int(q.eligible.sum()),'late_quarters':int((q.modified_at>q.issue).sum()),'old_quarters':int((q.modified_at<q.issue-pd.Timedelta(days=3)).sum()),'eligible_hours':len(h),'eligible_target_days':int(h.date.nunique())}

def capture(root=PRIVATE):
    """Capture tomorrow's FI monitoring position before the fixed 08 UTC issue.
    Do not overwrite or pretend that a retrospectively fetched value is vintage.
    The private directory must be persistent to provide future evidence.
    """
    now=pd.Timestamp.now(tz='UTC')
    origin=now.tz_convert(TZ).tz_localize(None).normalize()
    issue=origin.tz_localize('UTC')+pd.Timedelta(hours=8)
    if not issue-pd.Timedelta(hours=3)<=now<issue:
        raise ValueError('Capture only during 05–08 UTC on the issue date')
    date=origin+pd.Timedelta(days=1)
    start=date.tz_localize(TZ).tz_convert('UTC')
    stop=(date+pd.Timedelta(days=1)).tz_localize(TZ).tz_convert('UTC')
    dest=Path(root)/'live'/f'{origin.date()}.json'
    if dest.exists():raise FileExistsError('Immutable private capture already exists')
    j,body=request('preliminaryDomain',start,stop)
    retrieved=pd.Timestamp.now(tz='UTC')
    if retrieved>=issue:raise ValueError('Capacity response arrived after issue')
    if j['totalRowsWithFilter']!=len(j['data']):raise ValueError('Incomplete snapshot pagination')
    rows=fi_rows(j,start,stop)
    q=pd.DataFrame(rows)
    h,audit=hour_features(q)
    if len(h)!=int((stop-start)/pd.Timedelta(hours=1)) or (pd.to_datetime(q.modified_at,utc=True)>retrieved).any():
        raise ValueError('Incomplete or inconsistent forecast-time snapshot')
    # Write only aggregate FI rows privately; no grid element values.
    snapshot={'issue':stamp(issue),'retrieved_at':stamp(retrieved),'target_date':str(date.date()),
              'response_sha256':hashlib.sha256(body).hexdigest(),'hours':len(h),'quarter_rows':rows}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('x') as f:json.dump(snapshot,f,indent=2)
    result={k:snapshot[k] for k in ('issue','retrieved_at','target_date','hours')}
    result['quarter_hours']=len(rows)
    print(json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start');p.add_argument('--stop');p.add_argument('--days',type=int,default=2);p.add_argument('--workers',type=int,default=2);p.add_argument('--root',default=str(PRIVATE));p.add_argument('--capture',action='store_true');a=p.parse_args()
    if a.capture:capture(a.root)
    elif a.start and a.stop:collect(a.start,a.stop,a.root,a.days,a.workers)
    else:p.error('Supply --capture or --start and --stop')
