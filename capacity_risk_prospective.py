"""Private lead-1 JAO prospective risk pair (no automatic collection).
Both variants share weather, past prices and Sweden balance predictors.
JAO is an archived aggregate preliminary net-position scenario, not firm
imports. No historical vintage guarantee; actual receipts mandatory live.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import TZ
from jao_capacity_research import PREP,ISSUE,risk
from collect_jao_preliminary import PRIVATE,ROWS,hour_features
from collect_esett_sweden import ROOT as SE_ROOT
from swedish_surplus_research import OOF
from swedish_surplus_prospective import (ADDED,FEATURES,expected,live_sweden,
    decode_fallback_weather,decode_exact_weather,SNAPS as SE_SNAPS,validate as validate_sweden)
from train_weather_challenger import split,frames,load_prices,prior_prices
from train_nordic_weather_shadow import attach
from publish_wind_hybrid_shadow import cutoff
from spike_price_research import risk_fit,label
from ensemble_research import risk_threshold,event_metrics
from scarcity_risk_research import budget_threshold
from wind_hybrid_model import save

VERSION='jao_public_weather_sweden_risk_lead1_v1'
CAP=['fb_import_max_mw','fb_import_min_quarter_mw','fb_export_max_mw','fb_net_position_min_mw']
BASE=FEATURES+ADDED
HIST=PRIVATE/'prospective_capacity_historical.json'
SNAPS=PRIVATE/'prospective_capacity_risk'
SCORES=PRIVATE/'prospective_capacity_scores.json'

def attach_cap(d,h):
    z=d.merge(h[['origin','target',*CAP]],on=['origin','target'],how='inner',validate='one_to_one')
    if (z.lead!=1).any() or not np.isfinite(z[CAP]).all().all():raise ValueError('Invalid lead-1 scenario')
    return z

def history():
    d,bv,bt,*_=pd.read_pickle(PREP)
    p=pd.read_pickle(OOF)
    d=d.merge(p[['origin','target','exact_run',*ADDED]],on=['origin','target','exact_run'],validate='one_to_one').dropna(subset=ADDED)
    tr,v,tf,t,_,_=split(d,ISSUE)
    h,_=hour_features(pd.read_csv(PRIVATE/ROWS))
    return d,bv,bt,*[attach_cap(k,h) for k in (tr,v,tf,t)],h

def calibrate(tr,v):
    fs={'control':BASE,'capacity':BASE+CAP};models={};budget=None
    for name,f in fs.items():
        m=risk_fit(tr,f,20);p=m.predict_proba(v[f])[:,1]
        if name=='control':th=risk_threshold(label(v,20),p);budget=int((p>=th).sum())
        else:th=budget_threshold(p,budget)
        models[name]=(float(th),p)
    return models

def historical():
    _,bv,bt,tr,v,tf,t,_=history();c=calibrate(tr,v);out={'version':VERSION,'training_rows':[len(tr),len(tf)],'models':{},'note':'Historical latest modification-time proxy, inspected test. Same lead-1 eligible pairs and earlier full validation alert budget; no promotion.'}
    for name,f in [('control',BASE),('capacity',BASE+CAP)]:
        th,p=c[name];pt=risk_fit(tf,f,20).predict_proba(t[f])[:,1]
        a=v[['origin','target','date','actual']].assign(risk20=p).merge(bv[['origin','target']],on=['origin','target'],validate='one_to_one')
        b=t[['origin','target','date','actual']].assign(risk20=pt).merge(bt[['origin','target']],on=['origin','target'],validate='one_to_one')
        out['models'][name]={'threshold':th,'validation':risk(a,th),'test':risk(b,th)}
        print(name,out['models'][name],flush=True)
    save(HIST,out);return c

def receipt(path,origin):
    raw=Path(path).read_bytes();s=json.loads(raw);issue=origin.tz_localize('UTC')+pd.Timedelta(hours=8)
    retrieved=pd.Timestamp(s['retrieved_at']).tz_convert('UTC')
    if pd.Timestamp(s['issue']).tz_convert('UTC')!=issue or not issue-pd.Timedelta(hours=3)<=retrieved<issue:raise ValueError('Capacity not captured before issue')
    date=origin+pd.Timedelta(days=1)
    if s['target_date']!=str(date.date()):raise ValueError('Wrong capacity delivery date')
    q=pd.DataFrame(s['quarter_rows']);h,_=hour_features(q);grid=expected(origin);grid=grid[grid.tz_convert(TZ).tz_localize(None).normalize()==date]
    if not pd.DatetimeIndex(h.target).equals(grid) or s['hours']!=len(grid) or len(q)!=4*len(grid) or (pd.to_datetime(q.modified_at,utc=True)>retrieved).any():raise ValueError('Incomplete original capacity receipt')
    return h,retrieved,hashlib.sha256(raw).hexdigest()

def validate(s):
    origin=pd.Timestamp(s['origin']);generated=pd.Timestamp(s['generated_at']).tz_convert('UTC');date=origin+pd.Timedelta(days=1)
    if s['version']!=VERSION or not origin.tz_localize('UTC')+pd.Timedelta(hours=8)<=generated<=cutoff(date):raise ValueError('Forecast generated outside eligible issue window')
    issue=origin.tz_localize('UTC')+pd.Timedelta(hours=8)
    if not issue-pd.Timedelta(hours=3)<=pd.Timestamp(s['capacity_received'])<issue or not issue<=pd.Timestamp(s['weather_received'])<=generated or pd.Timestamp(s['training_through'])>=origin:raise ValueError('Future or invalid receipt information')
    if pd.Timestamp(s['weather_run'])!=origin.tz_localize('UTC')-pd.Timedelta(hours=6 if s.get('weather_fallback',True) else 0):raise ValueError('Wrong archived weather run')
    grid=expected(origin);grid=grid[grid.tz_convert(TZ).tz_localize(None).normalize()==date]
    if not pd.DatetimeIndex(pd.to_datetime([x['target'] for x in s['hourly']],utc=True)).equals(grid):raise ValueError('Incomplete target hours')
    for name in ('control','capacity'):
        p=[x[name+'_risk20'] for x in s['hourly']]+[s['thresholds'][name]]
        if not np.isfinite(p).all() or min(p)<0 or max(p)>1:raise ValueError('Invalid scores')
    return generated

def capture():
    started=pd.Timestamp.now(tz='UTC');origin=started.tz_convert(TZ).tz_localize(None).normalize();date=origin+pd.Timedelta(days=1)
    if started>cutoff(date):raise ValueError('Tomorrow already past conservative price cutoff')
    dest=SNAPS/f'{origin.date()}.json'
    if dest.exists():raise FileExistsError('Immutable private forecast already archived')
    cap,cap_time,digest=receipt(PRIVATE/'live'/f'{origin.date()}.json',origin)
    se=json.loads((SE_SNAPS/f'{origin.date()}.json').read_text());validate_sweden(se)
    name=se['weather_receipt']
    if not name or Path(name).name!=name:raise ValueError('Original weather receipt required')
    wbytes=(SE_ROOT/'prospective_weather_receipts'/name).read_bytes();wraw=json.loads(gzip.decompress(wbytes));received=pd.Timestamp(wraw['received']);run=pd.Timestamp(wraw['run'])
    if received>pd.Timestamp(se['generated_at']) or received>started:raise ValueError('Weather archive arrived too late')
    if run!=pd.Timestamp(se['weather_run']):raise ValueError('Weather archive run mismatch')
    if se['weather_fallback']:w,n=decode_fallback_weather(origin,wraw['fi'],wraw['nordic'],run)
    else:w,n=decode_exact_weather(origin,wraw)
    w['origin']=origin;w['exact_run']=1;n['origin']=origin;n['exact_run']=1
    raw=load_prices('history/prices.csv',started,refresh=True);actual,daily=prior_prices(raw,started)
    if daily.loc[:origin-pd.Timedelta(days=1)].last_valid_index()!=origin-pd.Timedelta(days=1):raise ValueError('Missing prior completed day prices')
    q,long=frames(w,actual,daily);q,_,_=attach(q,long,w,n);q=q.sort_values('target');q=live_sweden(q,origin);q=attach_cap(q,cap).sort_values('target')
    d,_,_,tr,v,_,_,h=history();c=calibrate(tr,v)
    d=attach_cap(d[(d.date<origin)&d.actual.notna()],h)
    if d.date.max()>=origin:raise ValueError('Future label')
    pred={name:risk_fit(d,fs,20).predict_proba(q[fs])[:,1] for name,fs in [('control',BASE),('capacity',BASE+CAP)]}
    generated=pd.Timestamp.now(tz='UTC')
    s={'version':VERSION,'origin':str(origin.date()),'generated_at':generated.isoformat(),'capacity_received':cap_time.isoformat(),
       'capacity_receipt_sha256':digest,'weather_received':received.isoformat(),'weather_run':run.isoformat(),'weather_fallback':bool(se['weather_fallback']),'weather_sha256':hashlib.sha256(wbytes).hexdigest(),
       'training_through':str(d.date.max().date()),'training_rows':len(d),'thresholds':{k:v[0] for k,v in c.items()},
       'hourly':[{'target':t.isoformat(),**{k+'_risk20':float(p[i]) for k,p in pred.items()}} for i,t in enumerate(q.target)],
       'note':'Private original JAO receipt + earlier fallback weather receipt; paired public-weather Sweden risk model. No private notice model, no automatic adoption.'}
    validate(s);dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open('x') as f:json.dump(s,f,indent=2,allow_nan=False);f.write('\n')
    save(SCORES,evaluate(actual,generated));print('Private prospective capacity comparison archived',s['generated_at'],len(s['hourly']),flush=True)

def evaluate(actual,now,root=SNAPS):
    rows=[];paths=sorted(Path(root).glob('????-??-??.json'))
    for p in paths:
        s=json.loads(p.read_text());gen=validate(s)
        if p.stem!=s['origin'] or gen>now:raise ValueError('Invalid snapshot archive')
        for h in s['hourly']:
            t=pd.Timestamp(h['target']);a=actual.get(t,np.nan)
            if t+pd.Timedelta(hours=2)<=now and np.isfinite(a):
                rows.append({**h,'origin':s['origin'],'actual':float(a),'date':str(t.tz_convert(TZ).date()),**{k+'_threshold':v for k,v in s['thresholds'].items()}})
    q=pd.DataFrame(rows);out={'version':VERSION,'updated_at':now.isoformat(),'snapshots':len(paths),'settled_pairs':len(q),'models':{},'status':'collecting'}
    if q.empty:return out
    y=label(q,20);days=int(q.date.nunique());events=int(q.loc[y==1,'date'].nunique())
    for k in ('control','capacity'):
        prob=q[k+'_risk20'].to_numpy();alerts=prob>=q[k+'_threshold'].to_numpy();tp=int((alerts&(y==1)).sum());fp=int((alerts&(y==0)).sum());fn=int((~alerts&(y==1)).sum())
        m=event_metrics(y,prob,.5);m.update(alerts=int(alerts.sum()),true_positive=tp,false_positive=fp,false_negative=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,days=days,event_days=events);out['models'][k]=m
    if days>=30 and events>=10:out['status']='review_sample_available'
    return out

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--historical',action='store_true');a.add_argument('--score-only',action='store_true');a=a.parse_args()
    if a.historical:historical()
    elif a.score_only:
        now=pd.Timestamp.now(tz='UTC');actual,_=prior_prices(load_prices('history/prices.csv',now,True),now);save(SCORES,evaluate(actual,now))
    else:capture()
