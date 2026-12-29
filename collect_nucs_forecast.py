"""Private NUCS IG-184 forecast ingestion (W-1/M-1).
Use only exports from the dedicated forecast view or authorized API queries.
Retain actual receipt time, delivery scope, source provenance and signed bounds.
Never treat the reference scenario as cleared or guaranteed market capacity.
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
COLUMNS=['direction','start','end','mw','reason']


def utc(value):
    t=pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:raise ValueError('UTC offset required')
    return t.tz_convert('UTC')


def xml_documents(raw):
    if len(raw)>MAX_BYTES:raise ValueError('Response too large')
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            entries=[i for i in z.infolist() if i.filename.lower().endswith('.xml') and not i.is_dir()]
            if not entries or len(entries)>2000 or sum(i.file_size for i in entries)>MAX_BYTES:raise ValueError('Empty/oversized XML archive')
            for i in entries:yield z.read(i)
    else:yield raw


def local_tags(root):
    for node in root.iter():node.tag=node.tag.rsplit('}',1)[-1]
    return root


def decode(raw,horizon,received):
    """Dedicated forecast response only; not individual-outage data.
    Decode block curves and latest revisions. B27 is a rejected calculation;
    B84 is an explicitly marked reference. Unknown markers remain unknown.
    A cancellation-only valid document is allowed to invalidate an archived scope.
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
            if not rid or rev<1:raise ValueError('Missing revision identity')
            old=docs.get(rid)
            if old and rev==old[0] and ET.tostring(doc)!=ET.tostring(old[1]):raise ValueError('Conflicting revision')
            if old is None or rev>old[0]:docs[rid]=(rev,doc)
    if not docs:raise ValueError('No matching A78 forecast documents')
    rows=[];cancelled=0
    for rev,doc in docs.values():
        status=doc.findtext('docStatus/value')
        if status=='A09':cancelled+=1;continue
        if status not in ('A05','A36'):raise ValueError('Unrecognized document status')
        for ts in doc.findall('TimeSeries'):
            inbound=ts.findtext('in_Domain.mRID')==FI;outbound=ts.findtext('out_Domain.mRID')==FI
            if not (inbound or outbound):continue
            if inbound==outbound:raise ValueError('Ambiguous FI direction')
            if (inbound and ts.findtext('out_Domain.mRID')) or (outbound and ts.findtext('in_Domain.mRID')):raise ValueError('Unexpected bilateral record; not a forecasted zone bound')
            if ts.findtext('quantity_Measurement_Unit.name')!='MAW' or ts.findtext('curveType')!='A03':raise ValueError('Unsupported units/curve')
            direction='min_np_mw' if inbound else 'max_np_mw'
            reasons={r.findtext('code') for r in ts.findall('Reason')}
            reason='failed' if 'B27' in reasons else 'reference' if 'B84' in reasons else 'unclassified'
            for period in ts.findall('Available_Period'):
                start,end=utc(period.findtext('timeInterval/start')),utc(period.findtext('timeInterval/end'))
                resolution=pd.Timedelta(period.findtext('resolution'))
                if resolution not in [pd.Timedelta(minutes=x) for x in (1,15,30,60)] or end<=start or (end-start)%resolution:raise ValueError('Invalid period grid')
                points=sorted((int(p.findtext('position')),float(p.findtext('quantity'))) for p in period.findall('Point'))
                if not points or points[0][0]!=1 or len({p for p,v in points})!=len(points):raise ValueError('Missing initial or duplicate point')
                for i,(pos,mw) in enumerate(points):
                    a=start+(pos-1)*resolution;b=start+(points[i+1][0]-1)*resolution if i+1<len(points) else end
                    if not (start<=a<b<=end) or not np.isfinite(mw) or abs(mw)>100000:raise ValueError('Invalid net position interval')
                    rows.append({'direction':direction,'start':a,'end':b,'mw':mw,'reason':reason})
    if not rows:
        if cancelled==len(docs):return pd.DataFrame(columns=COLUMNS)
        raise ValueError('No real Finland net positions in active response')
    out=pd.DataFrame(rows).drop_duplicates().sort_values(['direction','start'])
    for _,g in out.groupby('direction'):
        if (g.start.iloc[1:].to_numpy()<g.end.iloc[:-1].to_numpy()).any():raise ValueError('Overlapping net-position intervals')
    # A missing direction remains missing; the authoritative scoped receipt
    # must not silently be replaced by an older complete scenario.
    return out


def archive(raw,horizon,root=PRIVATE,received=None,*,start=None,end=None,provenance='manual_forecast_zip'):
    synthetic=received is not None
    received=utc(received if synthetic else datetime.now(timezone.utc))
    rows=decode(raw,horizon,received)
    if start is None or end is None:
        # Legacy fixture calls only; real captures always declare the selected
        # whole delivery window, including gaps and cancelled intervals.
        if not synthetic or rows.empty or start is not None or end is not None:raise ValueError('Explicit delivery scope required')
        start,end=rows.start.min(),rows.end.max()
    start,end=utc(start),utc(end)
    if not start<end or end-start>pd.Timedelta(days=35):raise ValueError('Invalid bounded delivery scope')
    if provenance not in ('manual_forecast_zip','api_handbook','api_portal'):raise ValueError('Unknown receipt provenance')
    if not rows.empty and not ((rows.start<end)&(rows.end>start)).any():raise ValueError('Response outside requested scope')
    digest=hashlib.sha256(raw).hexdigest();root=Path(root);root.mkdir(parents=True,exist_ok=True)
    label=f'{received.strftime("%Y%m%dT%H%M%S%fZ")}-{horizon}-{digest[:12]}'
    raw_path=root/(label+'.bin');meta_path=root/(label+'.json')
    with raw_path.open('xb') as f:f.write(raw)
    meta={'received':received.isoformat(),'horizon':horizon,'source':SOURCE,'provenance':provenance,'scope_start':start.isoformat(),'scope_end':end.isoformat(),'sha256':digest,'raw':raw_path.name,'intervals':len(rows)}
    with meta_path.open('x') as f:json.dump(meta,f,indent=2)
    return meta


def interval_bounds(rows,start,end):
    """Time-weight exact blocks, including sub-hour boundary changes.
    Any minute without two coherent bounds or any explicit B27 fails closed.
    """
    if rows.empty:return None
    a=rows[(rows.start<end)&(rows.end>start)]
    edges=sorted({start,end}|{max(start,t) for t in a.start}|{min(end,t) for t in a.end})
    sums=dict(min_np_mw=0.,max_np_mw=0.,import_mean_mw=0.,export_mean_mw=0.,domain_width_mw=0.,forced_export_fraction=0.,reference_fraction=0.)
    import_min=np.inf;duration=(end-start).total_seconds()
    for lo,hi in zip(edges,edges[1:]):
        pairs={}
        for direction in ('min_np_mw','max_np_mw'):
            q=a[(a.direction==direction)&(a.start<=lo)&(a.end>=hi)]
            if len(q)!=1 or q.iloc[0].reason=='failed':return None
            pairs[direction]=q.iloc[0]
        v,w=(float(pairs[k].mw) for k in ('min_np_mw','max_np_mw'))
        if v>w:return None
        weight=(hi-lo).total_seconds()/duration;imp=max(0.,-v);exp=max(0.,w)
        values=dict(min_np_mw=v,max_np_mw=w,import_mean_mw=imp,export_mean_mw=exp,domain_width_mw=w-v,
                    forced_export_fraction=float(v>0),reference_fraction=float(all(p.reason=='reference' for p in pairs.values())))
        for k,x in values.items():sums[k]+=weight*x
        import_min=min(import_min,imp)
    return {**sums,'import_min_mw':float(import_min)}


class Receipts:
    """Read and hash once per operation, prioritize weekly over monthly scopes.
    Inside a scope, newest known receipt governs all minutes, including gaps.
    """
    def __init__(self,root=PRIVATE):
        self.root=Path(root);self.items=[];self.cache={}
        for p in sorted([*self.root.glob('*-week-*.json'),*self.root.glob('*-month-*.json')]):
            m=json.loads(p.read_text());seen=utc(m['received']);h=m['horizon'];a=utc(m['scope_start']);b=utc(m['scope_end'])
            raw_path=self.root/m['raw']
            if h not in HORIZONS or not a<b or raw_path.parent!=self.root or raw_path.is_symlink() or raw_path.suffix!='.bin':raise ValueError('Invalid archive metadata')
            self.items.append((h=='week',seen,a,b,m,raw_path))
        self.items.sort(key=lambda x:(x[0],x[1]),reverse=True)
    def rows(self,item):
        _,seen,_,_,m,p=item;key=str(p)
        if key not in self.cache:
            raw=p.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=m['sha256']:raise ValueError('Archive hash mismatch')
            self.cache[key]=decode(raw,m['horizon'],seen)
        return self.cache[key]
    def choose(self,cutoff,target):
        cutoff,target=utc(cutoff),utc(target);end=target+pd.Timedelta(hours=1)
        if cutoff>=target:raise ValueError('Target must be later than forecast cutoff')
        for item in self.items:
            _,seen,a,b,m,_=item
            if seen>cutoff or a>=end or b<=target:continue
            if a>target or b<end:return None
            vals=interval_bounds(self.rows(item),target,end)
            if vals is None:return None
            return {**vals,'horizon':m['horizon'],'received':seen.isoformat(),'receipt_sha256':m['sha256']}
        return None


def choose_bounds(root,cutoff,target):return Receipts(root).choose(cutoff,target)


def query_params(horizon,start,end,schema='handbook'):
    start,end=utc(start),utc(end)
    if not start<end or end-start>pd.Timedelta(days=35):raise ValueError('Use bounded request windows up to 35 days')
    params={'documentType':'A78','periodStart':start.strftime('%Y%m%d%H%M'),'periodEnd':end.strftime('%Y%m%d%H%M')}
    if schema=='handbook':params['fbForecast']=HORIZONS[horizon]
    elif schema=='portal':params.update(processType=HORIZONS[horizon],fbForecast='true',in_Domain=FI,out_Domain=FI)
    else:raise ValueError('Unknown API schema')
    return params


def fetch(horizon,start,end,schema='handbook'):
    # A token alone does not establish entitlement to use or redistribute data.
    if os.environ.get('NUCS_API_ACCESS_CONFIRMED')!='1':raise PermissionError('Confirm NUCS API permission and terms before automated access')
    token=os.environ.get('NUCS_API_TOKEN')
    if not token:raise RuntimeError('NUCS_API_TOKEN required; alternatively import official forecast ZIP locally')
    params={'securityToken':token,**query_params(horizon,start,end,schema)}
    try:
        with urlopen(Request(API+'?'+urlencode(params),headers={'User-Agent':'Sahkoennuste private research','Accept':'application/xml, application/zip'}),timeout=60) as response:
            raw=response.read(MAX_BYTES+1)
    except Exception as e:
        # Never log the exception message / URL containing the token.
        raise RuntimeError(f'NUCS request failed ({type(e).__name__}, status {getattr(e,"code","unknown")})') from None
    if len(raw)>MAX_BYTES:raise ValueError('Response too large')
    return raw

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--horizon',choices=HORIZONS,required=True);p.add_argument('--start',required=True);p.add_argument('--end',required=True);p.add_argument('--import-file',type=Path);p.add_argument('--api-schema',choices=['handbook','portal'],default='handbook');a=p.parse_args()
    if a.import_file:raw=a.import_file.read_bytes();provenance='manual_forecast_zip'
    else:raw=fetch(a.horizon,a.start,a.end,a.api_schema);provenance='api_'+a.api_schema
    m=archive(raw,a.horizon,start=a.start,end=a.end,provenance=provenance);print('Archived private receipt',m['received'],'interval count',m['intervals'])
