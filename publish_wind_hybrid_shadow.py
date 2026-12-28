"""Prospective weather-only hybrid wind forecast, separate from price production.
Archive actual receipt/creation time once per origin; track settled results.
No backdating, no historical operator backfill, no automatic promotion.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from collect_gfs_runs import CACHE as GFS_CACHE,fetch_run as fetch_gfs,seed_cache
from collect_regional_wind_weather import CACHE as REGION_CACHE,expected as expected_short,exact as fetch_regional,restore_bootstrap,load as load_regional
from collect_ecmwf_wind import CACHE as ECMWF_CACHE,fetch_run as fetch_ecmwf,restore as restore_ecmwf,load as load_ecmwf
from evaluate_wind_forecast import hourly_actual,candidates,forecast_hours
from wind_hybrid_model import (CONFIG,TZ,SHORT_FEATURES,DAILY_FEATURES,LONG_GROUPS,LOW,save,short_frame,daily_frame,daily_actual,
    older_daily,load_gfs,match_daily,select_train,fit_model,predict,metrics)

SNAPS=Path('evaluation/wind_hybrid_shadow/snapshots');WEATHER=Path('history/wind_shadow_weather')
OUTPUT=Path('docs/forecast-wind-hybrid-shadow.json');EVALUATION=Path('evaluation/wind_hybrid_shadow_evaluation.json')
SOURCES={'gfs':Path(GFS_CACHE),'regional':Path(REGION_CACHE),'ecmwf':Path(ECMWF_CACHE)}


def restore_weather(root=WEATHER,sources=SOURCES):
    for name,cache in sources.items():
        cache.mkdir(parents=True,exist_ok=True)
        for p in (Path(root)/name).glob('????-??-??.csv.gz'):
            dest=cache/p.name
            if dest.exists() and dest.read_bytes()!=p.read_bytes():raise ValueError('Archived weather has conflicting cached bytes')
            if not dest.exists():shutil.copyfile(p,dest)


def archive_weather(origin,source,root=WEATHER,sources=SOURCES):
    p=sources[source]/f'{origin.date()}.csv.gz';dest=Path(root)/source/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if dest.read_bytes()!=p.read_bytes():raise ValueError('Weather vintage already archived differs')
    else:shutil.copyfile(p,dest)


def cutoff(date):
    # Conservative 12:00 Finnish local time, on prior calendar day, then
    # safety buffer 15 min. Localize after combining wall clock for DST.
    return (pd.Timestamp(date).normalize()-pd.Timedelta(days=1)+pd.Timedelta(hours=12)).tz_localize(TZ).tz_convert('UTC')-pd.Timedelta(minutes=15)


def envelope(point,centers,band):
    if not np.isfinite([point,*centers,*band]).all() or band[0]>band[1]:raise ValueError('Invalid wind interval')
    return [float(max(0,min(point,min(centers)+band[0]))),float(max(point,max(centers)+band[1]))]


def operator_input(origin,now,root):
    day=origin.tz_localize('UTC');latest=candidates(root,now).get(day)
    if latest is None:return pd.Series(dtype=float),None
    receipt,path=latest;d=forecast_hours(path,receipt,day);d=d[d.lead.isin([1,2])]
    return d.set_index('target').forecast,receipt


def build_short(d,origin,cfg,now,operator_root):
    f=SHORT_FEATURES[cfg['short_model']];model=fit_model(select_train(d,origin,180),f)
    q=d[(d.origin==origin)&(d.exact_run==1)].sort_values('target').copy()
    if not pd.DatetimeIndex(q.target).equals(expected_short(origin)):raise ValueError('Incomplete 1–5 day wind forecast')
    own=predict(model,q,f);op,receipt=operator_input(origin,now,operator_root);q['own']=own;q['operator']=op.reindex(q.target).to_numpy()
    rows=[]
    for h in q.itertuples():
        weight=float(cfg['operator_weight_by_lead'].get(str(h.lead),0.));official=float(h.operator) if np.isfinite(h.operator) and h.lead in (1,2) else None
        if official is None:weight=0.
        point=float((1-weight)*h.own+weight*official) if weight>0 else float(h.own)
        band=cfg['short_signed_error_band'][str(h.lead)];centers=[float(h.own)]+([official] if official is not None and weight>0 else [])
        bounds=envelope(point,centers,band)
        rows.append({'target':h.target.isoformat(),'date':str(h.date.date()),'lead':int(h.lead),'wind_mw':point,'own_mw':float(h.own),'fingrid_mw':official,'fingrid_weight':weight,
            'lower_mw':bounds[0],'upper_mw':bounds[1],'interval_type':'uncalibrated_source_disagreement_envelope' if weight>0 else 'historical_signed_error_band',
            'price_cutoff':cutoff(h.date).isoformat()})
    return rows,receipt


def build_long(g,e,obs,origin,cfg,ecmwf_available):
    # Training uses the same archived origin and target grid as research.
    tr_g,tr_e=match_daily(g[g.origin<origin],e[e.origin<origin]);training=cfg['long_training_variant']
    if training=='seasonal_prior':
        old=older_daily(obs);tr_g=pd.concat([old,tr_g],ignore_index=True);tr_e=pd.concat([old,tr_e],ignore_index=True)
    mg=fit_model(select_train(tr_g,origin,70),DAILY_FEATURES,daily=True);me=fit_model(select_train(tr_e,origin,70),DAILY_FEATURES,daily=True)
    a=g[g.origin==origin].sort_values('lead').copy()
    if a.lead.tolist()!=list(range(6,15)):raise ValueError('Missing 6–14 day GFS daily grid')
    a['gfs_mw']=predict(mg,a,DAILY_FEATURES)
    if ecmwf_available:
        b=e[e.origin==origin].sort_values('lead');aa,bb=match_daily(a,b)
        if aa.lead.tolist()!=list(range(6,15)):raise ValueError('Missing ECMWF daily grid')
        a['ecmwf_mw']=predict(me,bb,DAILY_FEATURES)
    else:a['ecmwf_mw']=np.nan
    out=[]
    for h in a.itertuples():
        group=next(k for k,l in LONG_GROUPS.items() if h.lead in l);e=float(h.ecmwf_mw) if np.isfinite(h.ecmwf_mw) else None
        weight=float(cfg['long_ecmwf_weight_by_lead'][str(h.lead)]) if e is not None else 0.
        selected=(1-weight)*h.gfs_mw+weight*e if weight>0 else h.gfs_mw
        fixed=.5*h.gfs_mw+.5*e if e is not None else None
        # When both models available, archive the independent 50/50 hypothesis
        # even if earlier validation chose all GFS. It is not a promoted model.
        bounds=envelope(selected,[h.gfs_mw,e] if e is not None else [h.gfs_mw],cfg['long_signed_error_band'][group]) if e is not None else [None,None]
        fix_band=envelope(fixed,[h.gfs_mw,e],cfg['long_fixed_signed_error_band'][group]) if fixed is not None else [None,None]
        out.append({'date':str(h.date.date()),'lead':int(h.lead),'wind_mw':float(selected),'gfs_mw':float(h.gfs_mw),'ecmwf_mw':e,'ecmwf_weight':weight,'fixed_blend_mw':float(fixed) if fixed is not None else None,
            'lower_mw':bounds[0],'upper_mw':bounds[1],'fixed_lower_mw':fix_band[0],'fixed_upper_mw':fix_band[1],
            'interval_type':'historical_band_widened_for_model_disagreement' if e is not None else 'unvalidated_missing_ecmwf','price_cutoff':cutoff(h.date).isoformat()})
    return out


def validate_snapshot(s):
    origin=pd.Timestamp(s['origin']);generated=pd.Timestamp(s['generated_at']).tz_convert('UTC');day=origin.tz_localize('UTC')
    if generated<day+pd.Timedelta(hours=8) or generated.date()!=day.date():raise ValueError('Invalid as-issued time')
    if s.get('operator_retrieved_at') is not None:
        receipt=pd.Timestamp(s['operator_retrieved_at']).tz_convert('UTC')
        if receipt>day+pd.Timedelta(hours=8) or receipt<day or receipt>generated:raise ValueError('Operator input after cutoff')
    h=s['hourly'];d=s['daily']
    if not pd.DatetimeIndex(pd.to_datetime([x['target'] for x in h],utc=True)).equals(expected_short(origin)):raise ValueError('Incomplete snapshot hours')
    for x in h:
        if pd.Timestamp(x['target']).tz_convert(TZ).date()!=pd.Timestamp(x['date']).date():raise ValueError('Hourly date mismatch')
    if [x['lead'] for x in d]!=list(range(6,15)):raise ValueError('Incomplete daily forecast')
    for x in h+d:
        date=pd.Timestamp(x['date']);lead=(date-origin).days
        if x['lead']!=lead or (x['price_eligible']!=(generated<=cutoff(date))):raise ValueError('Price cutoff mismatch')
        if not np.isfinite(x['wind_mw']) or x['wind_mw']<0:raise ValueError('Invalid forecast MW')
        if x.get('lower_mw') is not None and not 0<=x['lower_mw']<=x['wind_mw']<=x['upper_mw']:raise ValueError('Invalid forecast limits')
        if x in h and x['fingrid_weight']>0 and (lead not in (1,2) or s.get('operator_retrieved_at') is None or x['fingrid_mw'] is None):raise ValueError('Invalid operator blend')
    return generated


def score(rows,col):
    return metrics(rows,rows[col]) if len(rows) else metrics(rows,[])


def interval_score(rows,lo='lower_mw',hi='upper_mw'):
    if not len(rows):return {'n':0,'coverage':None,'mean_width_mw':None}
    q=rows.dropna(subset=[lo,hi]);return {'n':len(q),'coverage':float(((q.actual>=q[lo])&(q.actual<=q[hi])).mean()) if len(q) else None,'mean_width_mw':float((q[hi]-q[lo]).mean()) if len(q) else None}


def evaluate(obs,now,root=SNAPS):
    hs=[];ds=[];daily=daily_actual(obs);earliest=now.normalize()-pd.Timedelta(days=120)
    for p in sorted(Path(root).glob('????-??-??.json')):
        s=json.loads(p.read_text());gen=validate_snapshot(s)
        if p.stem!=s['origin']:raise ValueError('Snapshot origin does not match archive name')
        if gen>now:raise ValueError('Future snapshot')
        if gen<earliest:continue
        origin=pd.Timestamp(s['origin'])
        for h in s['hourly']:
            t=pd.Timestamp(h['target']);a=obs.get(t,np.nan)
            if t+pd.Timedelta(hours=3)<=now and gen<t and np.isfinite(a):hs.append(dict(h,origin=origin,date=pd.Timestamp(h['date']),actual=float(a)))
        for d in s['daily']:
            date=pd.Timestamp(d['date']);end=(date+pd.Timedelta(days=1)).tz_localize(TZ).tz_convert('UTC');a=daily.get(date,np.nan)
            if end+pd.Timedelta(hours=2)<=now and gen<date.tz_localize(TZ).tz_convert('UTC') and np.isfinite(a):ds.append(dict(d,origin=origin,date=date,actual=float(a)))
    report={'updated':now.isoformat(),'status':'collecting','hourly':{},'daily':{},'note':'Prospective first issued snapshots only; actual wind production may be revised. Separate price-eligible counts use real creation time. No automatic switching.'}
    h=pd.DataFrame(hs);d=pd.DataFrame(ds)
    for lead in range(1,6):
        q=h[h.lead==lead].copy() if len(h) else h;row={'own':score(q,'own_mw'),'selected':score(q,'wind_mw'),'interval':interval_score(q),'price_eligible_n':int(q.price_eligible.sum()) if len(q) else 0}
        if lead in (1,2):
            pair=q.dropna(subset=['fingrid_mw']).copy() if len(q) else q;row['matched_operator']={'own':score(pair,'own_mw'),'fingrid':score(pair,'fingrid_mw'),'selected':score(pair,'wind_mw'),'weights':{}}
            for w in (0.,.25,.5,.75,1.):
                if len(pair):pair['candidate']=(1-w)*pair.own_mw+w*pair.fingrid_mw
                row['matched_operator']['weights'][str(w)]=score(pair,'candidate')
            low_days=int(pair.loc[pair.actual<=LOW,'date'].nunique()) if len(pair) else 0
            row['review_sample_available']=bool(len(pair) and pair.origin.nunique()>=30 and pair.date.nunique()>=30 and low_days>=10)
        report['hourly'][str(lead)]=row
    for group,leads in LONG_GROUPS.items():
        q=d[d.lead.isin(leads)].copy() if len(d) else d;pair=q.dropna(subset=['ecmwf_mw','fixed_blend_mw']).copy() if len(q) else q
        report['daily'][group]={'selected_all':score(q,'wind_mw'),'matched':{col:score(pair,col) for col in ('gfs_mw','ecmwf_mw','wind_mw','fixed_blend_mw')},'selected_interval':interval_score(q),'fixed_interval':interval_score(pair,'fixed_lower_mw','fixed_upper_mw'),'price_eligible_n':int(q.price_eligible.sum()) if len(q) else 0,'review_sample_available':bool(len(pair) and pair.origin.nunique()>=30 and pair.date.nunique()>=30)}
    if all(report['hourly'][str(i)]['review_sample_available'] for i in (1,2)) and all(x['review_sample_available'] for x in report['daily'].values()):report['status']='review_sample_available'
    return report


def publish(operator_root='history/wind_forecast_snapshots'):
    start=pd.Timestamp.now(tz='UTC');origin=start.tz_localize(None).normalize()
    if start.hour<8:raise ValueError('Run at/after 08 UTC; no backdating')
    obs=hourly_actual('history/wind_power.csv');obs=obs[obs.index+pd.Timedelta(hours=3)<=start]
    if obs.last_valid_index() is None or start-obs.last_valid_index()>pd.Timedelta(hours=72):raise ValueError('Stale measured wind history')
    SNAP=SNAPS/f'{origin.date()}.json';cfg=json.loads(CONFIG.read_text())
    if SNAP.exists():
        payload=json.loads(SNAP.read_text());validate_snapshot(payload);save(OUTPUT,payload);save(EVALUATION,evaluate(obs,start));print('Existing immutable snapshot retained',flush=True);return payload
    restore_weather();seed_cache();restore_bootstrap();restore_ecmwf()
    fetch_gfs(origin);archive_weather(origin,'gfs');fetch_regional(origin,Path(REGION_CACHE));archive_weather(origin,'regional')
    try:fetch_ecmwf(origin);archive_weather(origin,'ecmwf');ecmwf_available=True
    except Exception as e:print('ECMWF unavailable; labeled GFS fallback',e,flush=True);ecmwf_available=False
    d=short_frame(load_regional(),obs);g=daily_frame(load_gfs(),obs);e=daily_frame(load_ecmwf(),obs)
    # Only training and prediction rows that can have existed by this issue.
    d=d[d.origin<=origin];g=g[g.origin<=origin];e=e[e.origin<=origin]
    hourly,receipt=build_short(d,origin,cfg,start,operator_root);daily=build_long(g,e,obs,origin,cfg,ecmwf_available)
    generated=pd.Timestamp.now(tz='UTC')
    for row in hourly+daily:row['price_eligible']=bool(generated<=pd.Timestamp(row['price_cutoff']))
    payload={'origin':str(origin.date()),'generated_at':generated.isoformat(),'forecast_kind':'research_shadow_only','config_version':cfg['version'],'calibration_as_of':cfg['calibration_as_of'],
        'operator_retrieved_at':receipt.isoformat() if receipt is not None else None,'ecmwf_available':ecmwf_available,'hourly':hourly,'daily':daily,
        'note':'Wind MW, not electricity price. 1–2 day fixed Fingrid weights when available, own forecast otherwise. Daily GFS/ECMWF validation-selected mix and 50/50 candidate. Uncertainty envelopes are not calibrated probabilities.'}
    validate_snapshot(payload);SNAP.parent.mkdir(parents=True,exist_ok=True)
    with SNAP.open('x') as out:json.dump(payload,out,ensure_ascii=False,indent=2,allow_nan=False);out.write('\n')
    save(OUTPUT,payload);save(EVALUATION,evaluate(obs,generated));print('Archived wind hybrid',origin.date(),len(hourly),'hours',len(daily),'days','eligible',sum(x['price_eligible'] for x in hourly+daily),flush=True);return payload

if __name__=='__main__':publish()
