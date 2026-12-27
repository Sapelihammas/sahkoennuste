"""Private research of classified outage reports, reservoir and capacity context.
No protected source records, per-target features or trained models published.
"""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from ensemble_research import prepare,labels,event_metrics,risk_threshold,SPIKE
from spike_outage_research import fit_risk,qualifies,paired_metrics
from train_weather_challenger import split,save_json
from train_nordic_weather_shadow import FEATURES
from market_outage_features import parse_revision,one_origin,GEN,BORDER,TZ
from nordic_market_features import hydro_context,HYDRO,NUCLEAR
from collect_nordic_market import SE_AREAS

ROOT=Path('experiments')
CAPACITY=ROOT/'artifacts/capacity/history/wind_capacity.csv'
TOTAL=GEN+BORDER+NUCLEAR
# Metadata enum not verified against API schema. Use neutral codes. Source
# reason-category distributions strongly suggest 1=unplanned and 2=planned.
# Retain a separate unknown class; never count categories as an additive MW sum.
TYPES=['type1','type2','unknown']
TYPE_FEATURES=[f'{k}_{t}' for k in TOTAL for t in TYPES]+[f'{k}_recent_notice' for k in TOTAL]
CAP_FEATURES=['capacity_lag30_mw','wind_capacity_scaled_proxy','day_wind_capacity_scaled_proxy']


def typed_revisions(path,parser):
    with open(path,encoding='utf-8') as f:raw=[json.loads(line) for line in f]
    first={};classifications={};revision_list=[];counts=Counter()
    for m in raw:
        r=parser(m);key=(r.thread,r.version)
        t={1:'type1',2:'type2'}.get(m.get('unavailabilityType'),'unknown')
        if key in classifications:raise ValueError('Duplicate revision')
        classifications[key]=t;first[r.thread]=min(first.get(r.thread,r.published),r.published)
        if r.periods:counts[t]+=1
        revision_list.append(r)
    return sorted(revision_list,key=lambda r:(r.published,r.version)),classifications,first,dict(counts)


def typed_grid(revisions,types,first,origins,fields):
    """Use latest as-of revision before filtering by report type or age.
    Cancellation and category changes displace earlier versions in all groups.
    Each subgroup retains the prior per-asset aggregation, so groups overlap
    and are deliberately NOT summed into a total.
    """
    latest={};i=0;frames=[];revs=sorted(revisions,key=lambda r:(r.published,r.version))
    for origin in sorted(pd.Timestamp(x) for x in set(origins)):
        cutoff=origin.tz_localize('UTC').value+8*60*60*10**9
        while i<len(revs) and revs[i].published<=cutoff:
            r=revs[i];previous=latest.get(r.thread)
            if previous is None or r.version>=previous.version:latest[r.thread]=r
            i+=1
        # First publication time known at issue; first observed revision is
        # only a lower bound on history where version 1 is missing.
        base=one_origin(latest,origin)[['origin','target']+fields]
        for name in TYPES+['recent_notice']:
            if name=='recent_notice':subset={k:r for k,r in latest.items() if cutoff-24*3600*10**9<=first[k]<=cutoff}
            else:subset={k:r for k,r in latest.items() if types[(k,r.version)]==name}
            a=one_origin(subset,origin)
            for k in fields:base[f'{k}_{name}']=a[k].to_numpy()
        frames.append(base)
    return pd.concat(frames,ignore_index=True)


def merge_outage_types(data):
    origins=data.origin.unique()
    fi=ROOT/'market_private/umm_fi_revisions.jsonl';se=ROOT/'nordic_private/se_nuclear_revisions.jsonl'
    parser=lambda m:parse_revision(m,production_areas=tuple(SE_AREAS+['SE1','SE2','SE3','SE4']),include_border=False,only_fuel=14)
    args=typed_revisions(fi,parse_revision);a=typed_grid(*args[:3],origins,GEN+BORDER)
    args_se=typed_revisions(se,parser);b=typed_grid(*args_se[:3],origins,[GEN[0]])
    b=b.rename(columns={f: f.replace(GEN[0],NUCLEAR[0]) for f in b if f.startswith(GEN[0])})
    d=data.merge(a,on=['origin','target'],how='left',validate='one_to_one').merge(b,on=['origin','target'],how='left',validate='one_to_one')
    if len(d)!=len(data) or not np.isfinite(d[TOTAL+TYPE_FEATURES]).all().all():raise ValueError('Incomplete outage grid')
    return d,{'active_revision_counts_by_type_fi':args[3],'active_revision_counts_by_type_se':args_se[3],
        'type_mapping':'Source numeric codes retained; local reason-code audit strongly suggests 1=unplanned and 2=planned, but source enum documentation unavailable. Do not market as definitive labels.'}


def attach_capacity(data,path=CAPACITY,lag_days=30):
    """Conservative historical lag, not a proof of original publication vintage.
    The Fingrid capacity series is explicitly subject to retrospective edits.
    No future interpolation or backward fill. Freshness bounded to 21 days
    beyond the already conservative 30-day observation lag.
    """
    cap=pd.read_csv(path);cap['timestamp']=pd.to_datetime(cap.timestamp,utc=True)
    if cap.timestamp.duplicated().any() or not cap.capacity_mw.between(100,30000).all():raise ValueError('Invalid capacity archive')
    origins=pd.DataFrame({'origin':pd.to_datetime(sorted(data.origin.unique()))})
    origins['cutoff']=(origins.origin-pd.Timedelta(days=lag_days)).dt.tz_localize(TZ).dt.tz_convert('UTC')
    z=pd.merge_asof(origins,cap.sort_values('timestamp'),left_on='cutoff',right_on='timestamp',direction='backward',tolerance=pd.Timedelta(days=21))
    z=z.rename(columns={'capacity_mw':CAP_FEATURES[0]})
    d=data.merge(z[['origin',CAP_FEATURES[0]]],on='origin',validate='many_to_one')
    d[CAP_FEATURES[1]]=d.wind_proxy*d[CAP_FEATURES[0]];d[CAP_FEATURES[2]]=d.day_wind_proxy*d[CAP_FEATURES[0]]
    return d,{'lag_days':lag_days,'origins_missing':int(z[CAP_FEATURES[0]].isna().sum()),'min_mw':float(z[CAP_FEATURES[0]].min()),'max_mw':float(z[CAP_FEATURES[0]].max()),'source':'Fingrid dataset 268 (revised historical forecast capacity). Past observation lag; original vintage not verified.'}


def run(as_of,output):
    _,data,_,issue,weather_audit=prepare(pd.Timestamp(as_of),refresh=False)
    data,audit=merge_outage_types(data)
    hydro,ha=hydro_context(data.origin.unique());data=data.merge(hydro,on='origin',how='left',validate='many_to_one')
    data,ca=attach_capacity(data)
    tr,val,tf,te,first_val,first_test=split(data,issue)
    variants={'weather':FEATURES,'total_outages':FEATURES+TOTAL,
        'classified_outages':FEATURES+TOTAL+TYPE_FEATURES,
        'hydro_and_capacity':FEATURES+HYDRO+CAP_FEATURES,
        'all_context':FEATURES+TOTAL+TYPE_FEATURES+HYDRO+CAP_FEATURES}
    metrics={}
    for name,f in variants.items():
        pv=fit_risk(tr,f).predict_proba(val[f])[:,1];th=risk_threshold(labels(val),pv)
        pt=fit_risk(tf,f).predict_proba(te[f])[:,1]
        m={'threshold':th,'validation':event_metrics(labels(val),pv,th),'test':event_metrics(labels(te),pt,th),
           'paired_v2':paired_metrics(te,pt,th),'by_lead':[]}
        for lead,g in te.assign(prob=pt).groupby('lead'):
            m['by_lead'].append({'lead':int(lead),**event_metrics(labels(g),g.prob,th)})
        metrics[name]=m;print(name,'validation',m['validation'],'test',m['test'],flush=True)
    base=metrics['weather'];eligible=[k for k,m in metrics.items() if k!='weather' and qualifies(base['validation'],m['validation'])]
    selected=max(eligible,key=lambda k:metrics[k]['validation']['average_precision']) if eligible else 'weather'
    report={'as_of':as_of,'status':'private_research_only_no_production_change','spike_snt_kwh_incl_vat':SPIKE,
        'validation_start':str(first_val.date()),'test_start':str(first_test.date()),'test_target_days':int(te.date.nunique()),
        'weather_coverage':weather_audit,'notice_coverage':audit,'hydro_coverage':ha,'capacity_coverage':ca,'models':metrics,
        'validation_selected':selected,'historical_gate_passed':selected!='weather' and qualifies(base['test'],metrics[selected]['test']),
        'limitations':'Previously inspected test. UMM reports are not complete physical availability. Type classes may overlap; never add them. Hydro/capacity archives may be retroactively revised. No actual forecasted flow-based data yet. Public/commercial data rights pending; no raw records, forecasts or trained models published.'}
    save_json(Path(output),report);print('selected',selected,'historical gate',report['historical_gate_passed'],flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--as-of',required=True);p.add_argument('--output',default='evaluation/spike_system_context_experiment.json');a=p.parse_args();run(a.as_of,a.output)
