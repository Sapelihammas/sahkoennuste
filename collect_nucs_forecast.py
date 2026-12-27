"""Private prospective collection of NUCS forecasted FB net positions (IG-184).
Based on Nordic RCC NUCS handbook v0.4, sections 4.5.1.1 and 5.3.
Not market-clearing transfer capacity. No raw/derived publication or CI.
Receipt timestamp, not XML creation date alone, governs feature availability.
"""
import argparse,hashlib,io,json,os,zipfile
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from xml.etree import ElementTree as ET
import pandas as pd
import numpy as np

API='https://www.nucs.net/api'
SOURCE='https://nordic-rcc.net/wp-content/uploads/2026/11/Publication-Handbook-NUCSv04.pdf'
PRIVATE=Path('experiments/market_private/nucs_forecast')
HORIZONS={'week':'A31','month':'A32'}
FI='10YFI-1--------U'
MAX_BYTES=40*1024*1024


def utc(value):
    t=pd.Timestamp(value)
    if t.tzinfo is None:raise ValueError('UTC offset required')
    return t.tz_convert('UTC')


def xml_documents(raw):
    if len(raw)>MAX_BYTES:raise ValueError('Response too large')
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            entries=[i for i in z.infolist() if i.filename.lower().endswith('.xml')]
            if sum(i.file_size for i in entries)>MAX_BYTES:raise ValueError('Expanded XML too large')
            for i in entries:yield z.read(i)
    else:yield raw


def local_tags(root):
    for node in root.iter():node.tag=node.tag.rsplit('}',1)[-1]
    return root


def decode(raw,horizon,received):
    """Return signed FI import/export net-position intervals from forecast only.
    Caller must supply the actual W-1/M-1 export from the official forecast
    endpoint/tab, NOT an arbitrary individual-outage document with same type.
    Reject conflicting overlaps, missing directions and future-created files.
    For A03 block curves, extend until next point or end of same period only.
    """
    received=utc(received);docs={}
    for x in xml_documents(raw):
        if b'<!DOCTYPE' in x.upper() or b'<!ENTITY' in x.upper():raise ValueError('Unsafe XML declaration')
        root=local_tags(ET.fromstring(x))
        nodes=[root] if root.tag=='Unavailability_MarketDocument' else root.findall('.//Unavailability_MarketDocument')
        for doc in nodes:
            if doc.findtext('type')!='A78' or doc.findtext('process.processType')!=HORIZONS[horizon]:continue
            created=utc(doc.findtext('createdDateTime'))
            if created>received:raise ValueError('Document from future')
            rid=doc.findtext('mRID');rev=int(doc.findtext('revisionNumber'))
            if not rid:raise ValueError('Missing revision identity')
            old=docs.get(rid)
            if old and rev==old[0] and ET.tostring(doc)!=ET.tostring(old[1]):raise ValueError('Conflicting revision')
            if old is None or rev>old[0]:docs[rid]=(rev,doc)
    rows=[]
    for rev,doc in docs.values():
        status=doc.findtext('docStatus/value')
        if status=='A09':continue
        if status not in ('A05','A36'):raise ValueError('Unrecognized document status')
        for ts in doc.findall('TimeSeries'):
            inbound=ts.findtext('in_Domain.mRID')==FI;outbound=ts.findtext('out_Domain.mRID')==FI
            if not (inbound or outbound):continue
            if inbound==outbound:raise ValueError('Ambiguous FI direction')
            # Forecast document should specify only one bidding-zone direction.
            if (inbound and ts.findtext('out_Domain.mRID')) or (outbound and ts.findtext('in_Domain.mRID')):raise ValueError('Unexpected bilateral record; not a forecasted zone bound')
            if ts.findtext('quantity_Measurement_Unit.name')!='MAW' or ts.findtext('curveType')!='A03':raise ValueError('Unsupported units/curve')
            direction='min_np_mw' if inbound else 'max_np_mw'
            for period in ts.findall('Available_Period'):
                start,end=utc(period.findtext('timeInterval/start')),utc(period.findtext('timeInterval/end'))
                resolution=pd.Timedelta(period.findtext('resolution'))
                if resolution not in [pd.Timedelta(minutes=x) for x in (1,15,30,60)] or end<=start or (end-start)%resolution:raise ValueError('Invalid period grid')
                points=sorted((int(p.findtext('position')),float(p.findtext('quantity'))) for p in period.findall('Point'))
                if not points or points[0][0]!=1 or len({p for p,v in points})!=len(points):raise ValueError('Missing initial or duplicate point')
                for i,(pos,mw) in enumerate(points):
                    a=start+(pos-1)*resolution;b=start+(points[i+1][0]-1)*resolution if i+1<len(points) else end
                    if not (start<=a<b<=end) or not np.isfinite(mw) or abs(mw)>100000:raise ValueError('Invalid net position interval')
                    rows.append({'direction':direction,'start':a,'end':b,'mw':mw})
    if not rows:raise ValueError('No valid forecasted Finnish net positions in response')
    out=pd.DataFrame(rows).drop_duplicates().sort_values(['direction','start'])
    for _,g in out.groupby('direction'):
        if (g.start.iloc[1:].to_numpy()<g.end.iloc[:-1].to_numpy()).any():raise ValueError('Overlapping net-position intervals')
    if set(out.direction)!={'min_np_mw','max_np_mw'}:raise ValueError('Both FI bounds required')
    return out


def archive(raw,horizon,root=PRIVATE,received=None):
    # received parameter only for synthetic tests. CLI always uses actual now.
    received=utc(received if received is not None else datetime.now(timezone.utc))
    rows=decode(raw,horizon,received)
    digest=hashlib.sha256(raw).hexdigest();root=Path(root);root.mkdir(parents=True,exist_ok=True)
    # Never overwrite: each immutable receipt includes the actual receipt time.
    label=f'{received.strftime("%Y%m%dT%H%M%S%fZ")}-{horizon}-{digest[:12]}'
    raw_path=root/(label+'.bin');meta_path=root/(label+'.json')
    with raw_path.open('xb') as f:f.write(raw)
    meta={'received':received.isoformat(),'horizon':horizon,'source':SOURCE,'sha256':digest,'raw':raw_path.name,'intervals':len(rows)}
    with meta_path.open('x') as f:json.dump(meta,f,indent=2)
    return meta


def choose_bounds(root,cutoff,target):
    """Only complete, unambiguous single-hour coverage. Shorter horizon first.
    Never use a receipt obtained after the cutoff, even if XML is older.
    """
    cutoff,target=utc(cutoff),utc(target);end=target+pd.Timedelta(hours=1)
    if cutoff>=target:raise ValueError('Target must be later than forecast cutoff')
    candidates=[]
    for p in Path(root).glob('*.json'):
        m=json.loads(p.read_text());seen=utc(m['received'])
        if seen>cutoff:continue
        candidates.append((m['horizon']=='week',seen,m))
    for _,seen,m in sorted(candidates,key=lambda x:(x[0],x[1]),reverse=True):
        raw_path=Path(root)/m['raw']
        if raw_path.parent!=Path(root):raise ValueError('Invalid archive path')
        raw=raw_path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=m['sha256']:raise ValueError('Archive hash mismatch')
        intervals=decode(raw,m['horizon'],seen);result={}
        for direction in ('min_np_mw','max_np_mw'):
            g=intervals[(intervals.direction==direction)&(intervals.start<=target)&(intervals.end>=end)]
            if len(g)==1:result[direction]=float(g.iloc[0].mw)
        if not result and not ((intervals.start<end)&(intervals.end>target)).any():continue
        # A newer partial forecast should not silently substitute older values.
        if len(result)!=2 or result['min_np_mw']>result['max_np_mw']:return None
        return {**result,'horizon':m['horizon'],'received':seen.isoformat()}
    return None


def fetch(horizon,start,end):
    token=os.environ.get('NUCS_API_TOKEN')
    if not token:raise RuntimeError('NUCS_API_TOKEN is required; alternatively import the official forecast ZIP locally')
    start,end=utc(start),utc(end)
    if not start<end or end-start>pd.Timedelta(days=35):raise ValueError('Use bounded request windows up to 35 days')
    params={'securityToken':token,'documentType':'A78','fbForecast':HORIZONS[horizon],
            'periodStart':start.strftime('%Y%m%d%H%M'),'periodEnd':end.strftime('%Y%m%d%H%M')}
    try:
        with urlopen(Request(API+'?'+urlencode(params),headers={'User-Agent':'Sahkoennuste private research','Accept':'application/xml, application/zip'}),timeout=60) as response:
            raw=response.read(MAX_BYTES+1)
    except Exception as e:
        # Never print the URL (contains secret), body or error with token.
        raise RuntimeError(f'NUCS request failed ({type(e).__name__}, status {getattr(e,"code","unknown")})') from None
    if len(raw)>MAX_BYTES:raise ValueError('Response too large')
    return raw

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--horizon',choices=HORIZONS,required=True);p.add_argument('--start');p.add_argument('--end');p.add_argument('--import-file',type=Path);a=p.parse_args()
    if a.import_file:raw=a.import_file.read_bytes()
    elif a.start and a.end:raw=fetch(a.horizon,a.start,a.end)
    else:p.error('Supply official --import-file or --start and --end with API token')
    m=archive(raw,a.horizon);print('Archived private receipt',m['received'],'interval count',m['intervals'])
