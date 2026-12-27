"""Private research: reconstruct UMM restrictions as known at each issue.
No raw records, unit names or per-hour features are suitable for public release.
Reported MW restrictions are NOT the market's final flow-based capacity.
"""
from collections import defaultdict, Counter
from dataclasses import dataclass
import json
import numpy as np
import pandas as pd
from collect_gfs_runs import expected_targets, TZ

FI="10YFI-1--------U"
STEP=15*60*10**9
GEN=["market_nuclear_out","market_wind_out","market_other_out"]
BORDER=["market_import_limit","market_export_limit"]
FEATURES=GEN+BORDER

@dataclass(frozen=True)
class Period:
    kind:str
    group:str
    child:str
    bucket:str
    start:int
    stop:int
    mw:float
    installed:float

@dataclass(frozen=True)
class Revision:
    thread:str
    version:int
    published:int
    periods:tuple
    max_end:int

def timestamp(value):
    return pd.Timestamp(value).value

def finite(value):
    try:
        v=float(value)
        return v if np.isfinite(v) and v>=0 else None
    except (ValueError,TypeError):
        return None

def fuel_bucket(fuel):
    return GEN[0] if fuel==14 else GEN[1] if fuel in (18,19) else GEN[2]

def parse_revision(m, production_areas=(FI,"FI"), include_border=True, only_fuel=None):
    items=[]
    if m["eventStatus"]==1:
        for typ in ("productionUnits","generationUnits","transmissionUnits"):
            for u in m.get(typ) or []:
                if typ=="transmissionUnits":
                    if not include_border:continue
                    a,b=u.get("inAreaName"),u.get("outAreaName")
                    if not a or not b or ((a=="FI") == (b=="FI")):continue
                    kind="border"; group=a+"→"+b;child=""
                    bucket=BORDER[0] if b=="FI" else BORDER[1]
                    cap=finite(u.get("installedCapacity"))
                else:
                    if u.get("areaEic") not in production_areas and u.get("areaName") not in production_areas:continue
                    if only_fuel is not None and u.get("fuelType")!=only_fuel:continue
                    kind="gen";group=u.get("productionUnitEic") or u.get("eic")
                    if not group:continue
                    child=u.get("eic") if typ=="generationUnits" and u.get("productionUnitEic") and u.get("eic")!=group else ""
                    child=child or ""
                    bucket=fuel_bucket(u.get("fuelType"))
                    cap=finite(u.get("productionUnitInstalledCapacity") if child else u.get("installedCapacity"))
                for p in u.get("timePeriods") or []:
                    try:start,stop=timestamp(p["eventStart"]),timestamp(p["eventStop"])
                    except (ValueError,TypeError,KeyError):continue
                    mw=finite(p.get("unavailableCapacity"))
                    if mw is None:
                        avail=finite(p.get("availableCapacity"));inst=finite(u.get("installedCapacity"))
                        if avail is None or inst is None:continue
                        mw=max(0,inst-avail)
                    if stop<=start or mw<=0 or mw>50000:continue
                    items.append(Period(kind,group,child,bucket,start,stop,mw,cap or 0.))
    return Revision(str(m["messageId"]),int(m["version"]),timestamp(m["publicationDate"]),tuple(items),max((p.stop for p in items),default=-1))

def load_revisions(path, parser=parse_revision):
    with open(path,encoding="utf-8") as f:raw=[json.loads(line) for line in f]
    versions=defaultdict(set);latest={}
    for m in raw:
        k=str(m["messageId"]);versions[k].add(int(m["version"]))
        if k not in latest or int(m["version"])>int(latest[k]["version"]):latest[k]=m
    audit={"revision_count":len(raw),"thread_count":len(versions),
           "threads_with_internal_version_gaps":sum(len(v)!=max(v)-min(v)+1 for v in versions.values()),
           "threads_first_version_above_one":sum(min(v)>1 for v in versions.values()),
           "latest_version_marked_outdated_at_fetch":sum(bool(m.get("isOutdated")) for m in latest.values()),
           "qualification":"Not full physical availability; regional API filter and pre-2021 events can omit records. Outdated flag is audited only, never a predictor."}
    return sorted(map(parser,raw),key=lambda r:(r.published,r.version)),audit

def overlay(out,p,t0,t1):
    a,b=max(t0,p.start),min(t1,p.stop)
    if a>=b:return
    idx0=(a-t0)//STEP;idx1=(b-t0+STEP-1)//STEP
    bins=np.arange(idx0,idx1,dtype=np.int64)*STEP+t0
    share=(np.minimum(bins+STEP,b)-np.maximum(bins,a))/STEP
    segment=out[idx0:idx1]
    np.maximum(segment,share*p.mw,out=segment)

def one_origin(latest,origin):
    hours=expected_targets(origin);t0=hours[0].value;t1=hours[-1].value+4*STEP;n=len(hours)*4
    gen={};border={};caps={};buckets={}
    for rev in latest.values():
        if rev.max_end<=t0:continue
        for p in rev.periods:
            if p.stop<=t0 or p.start>=t1:continue
            if p.kind=="border":
                key=(p.group,p.bucket)
                arr=border.setdefault(key,np.zeros(n));overlay(arr,p,t0,t1)
            else:
                key=(p.group,p.child)
                if key not in gen:gen[key]=np.zeros(n)
                overlay(gen[key],p,t0,t1)
                caps[p.group]=max(caps.get(p.group,0),p.installed)
                buckets[p.group]=p.bucket if p.bucket!=GEN[2] else buckets.get(p.group,p.bucket)
    parents=defaultdict(lambda:np.zeros(n));children=defaultdict(lambda:np.zeros(n))
    for (group,child),arr in gen.items():
        if child:children[group]+=arr
        else:np.maximum(parents[group],arr,out=parents[group])
    totals={k:np.zeros(n) for k in FEATURES}
    for group in set(parents)|set(children):
        arr=np.maximum(parents[group],children[group])
        if caps.get(group,0)>0:arr=np.minimum(arr,caps[group])
        totals[buckets[group]]+=arr
    for (_,bucket),arr in border.items():totals[bucket]+=arr
    out=pd.DataFrame({k:v.reshape(-1,4).mean(axis=1) for k,v in totals.items()})
    out["origin"]=pd.Timestamp(origin);out["target"]=hours
    return out

def features_by_origin(revisions,origins):
    latest={};i=0;frames=[]
    revs=sorted(revisions,key=lambda r:(r.published,r.version))
    for origin in sorted(pd.Timestamp(x) for x in set(origins)):
        cutoff=origin.tz_localize("UTC").value+8*60*60*10**9
        while i<len(revs) and revs[i].published<=cutoff:
            r=revs[i];previous=latest.get(r.thread)
            if previous is None or r.version>=previous.version:latest[r.thread]=r
            i+=1
        frames.append(one_origin(latest,origin))
    df=pd.concat(frames,ignore_index=True)
    df["date"]=df.target.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    return df
