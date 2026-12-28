"""Public-weather-only paired prospective price experiment.
One frozen feature definition, same price model with own vs blended MW.
The operator input is never fabricated for training or backdated for scoring.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from wind_hybrid_model import (SHORT_FEATURES, P95, CONFIG, short_frame, load_regional, fit_model, predict, select_train, save, expected_hours)
from train_weather_challenger import (price_context, calendar_context, prior_prices, load_prices, CONTEXT, CALENDAR, HOUR, model_weights, fit)
from forecast_extended import VAT,TZ
from sklearn.ensemble import HistGradientBoostingClassifier
from ensemble_research import event_metrics
from evaluate_wind_forecast import hourly_actual
from publish_wind_hybrid_shadow import SNAPS as WIND_SNAPS, validate_snapshot, cutoff, restore_weather
from collect_regional_wind_weather import restore_bootstrap

SNAPS=Path('evaluation/wind_price_shadow/snapshots')
OUT=Path('evaluation/wind_price_shadow_evaluation.json')
FEATURES=CONTEXT+CALENDAR+HOUR+['wind_mw','wind_fraction','wind_day_mean','wind_day_min','wind_ramp','temp_mean','day_temp_mean','low_fraction','icing_proxy',P95]
SELECTED='regional_spatial'
VERSION='wind_price_v1'

def oof_own(d):
    out=d.copy();blocks=out.origin.dt.to_period('Q').dt.start_time;out['own_mw']=np.nan
    for start in sorted(blocks.unique()):
        tr=out[(out.date<start)&out.actual.notna()&out[P95].notna()&(out[P95]>0)]
        if tr.date.nunique()<180:continue
        mask=(blocks==start)&out[P95].notna()&(out[P95]>0)
        fs=SHORT_FEATURES[SELECTED];out.loc[mask,'own_mw']=predict(fit_model(tr,fs),out.loc[mask],fs)
        print('Wind price OOF',start.date(),tr.date.nunique(),flush=True)
    return out

def price_frame(w,actual,daily):
    d=w.drop(columns=['actual'],errors='ignore').copy()
    ctx,hours,season=price_context(actual,daily)
    d=calendar_context(d,d.date,ctx,season)
    d['hour']=d.target.dt.tz_convert(TZ).dt.hour
    d=d.merge(hours,on=['origin','hour'],how='left',validate='many_to_one')
    d['temp_mean']=d[[col for col in d if col.endswith('_temp')]].mean(axis=1)
    g=d.groupby(['origin','date']).temp_mean
    d['day_temp_mean']=g.transform('mean').where(g.transform('size')==expected_hours(d.date))
    d['actual']=actual.reindex(d.target).to_numpy()
    return d

def wind_features(d,col):
    x=d.sort_values(['origin','target']).copy()
    x['wind_mw']=x[col]
    x['wind_fraction']=x.wind_mw/x[P95]
    g=x.groupby(['origin','date']).wind_mw
    complete=(g.transform('count')==expected_hours(x.date))&(g.transform('size')==expected_hours(x.date))
    x['wind_day_mean']=g.transform('mean').where(complete)
    x['wind_day_min']=g.transform('min').where(complete)
    by=x.groupby('origin')
    x['wind_ramp']=by.wind_mw.diff().where(by.target.diff()==pd.Timedelta(hours=1))
    return x

def train(d,cut):
    tr=d[(d.date<cut)&d.actual.notna()&d.own_mw.notna()&d.recent7.notna()&d.recent30.notna()].copy()
    if tr.date.nunique()<180:raise ValueError('Insufficient historical price dates')
    tr=wind_features(tr,'own_mw')
    point=fit(tr,FEATURES,'absolute_error')
    y=(tr.actual.to_numpy()*VAT>=20).astype(int)
    if np.min(np.bincount(y,minlength=2))<100:raise ValueError('Insufficient spike examples')
    risk=HistGradientBoostingClassifier(max_iter=120,learning_rate=.055,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=5,random_state=42,early_stopping=False)
    risk.fit(tr[FEATURES],y,sample_weight=model_weights(tr))
    return point,risk,len(tr)

def forecasts(d,point,risk,col):
    q=wind_features(d,col)
    return point.predict(q[FEATURES])*VAT,risk.predict_proba(q[FEATURES])[:,1]

def score(d,col,riskcol,threshold=.5):
    if not len(d):return {'n':0,'origins':0,'days':0,'spike_days':0,'mae':None,'spike_mae':None}
    a=d.actual.to_numpy()*VAT;p=d[col].to_numpy();e=p-a;high=a>=20
    return {'n':len(d),'days':int(d.date.nunique()),'origins':int(d.origin.nunique()),'spike_days':int(d.loc[high,'date'].nunique()),'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.mean(e**2))),
      'bias':float(e.mean()),'spike_n':int(high.sum()),'spike_mae':float(np.abs(e[high]).mean()) if high.any() else None,'normal_mae':float(np.abs(e[~high]).mean()) if (~high).any() else None,
      'risk':event_metrics(high.astype(int),d[riskcol].to_numpy(),threshold)}

def validate(s,w):
    wg=validate_snapshot(w);gen=pd.Timestamp(s['generated_at']).tz_convert('UTC')
    if s['origin']!=w['origin'] or s['wind_generated_at']!=w['generated_at'] or gen<wg or gen.date()!=wg.date():raise ValueError('Invalid source timestamp')
    if len(s['hourly'])!=len(w['hourly']):raise ValueError('Incomplete paired forecast')
    for r,h in zip(s['hourly'],w['hourly']):
        if any(r[k]!=h[k] for k in ('target','date','lead','own_mw','wind_mw','fingrid_weight')):raise ValueError('Source mismatch')
        if r['price_eligible']!=bool(h['price_eligible'] and gen<=cutoff(r['date'])):raise ValueError('Incorrect price cutoff')
        if not np.isfinite([r['own_price'],r['hybrid_price'],r['own_risk20'],r['hybrid_risk20']]).all() or not all(0<=r[k]<=1 for k in ('own_risk20','hybrid_risk20')):raise ValueError('Invalid price prediction')
        if r['fingrid_weight']==0 and abs(r['own_mw']-r['wind_mw'])>1e-8:raise ValueError('Unexpected wind change')
    return gen

def evaluate(actual,now,root=SNAPS,wind_root=WIND_SNAPS):
    rows=[]
    for p in sorted(Path(root).glob('????-??-??.json')):
        s=json.loads(p.read_text());w=json.loads((Path(wind_root)/p.name).read_text());gen=validate(s,w)
        if gen>now:raise ValueError('Future forecast')
        if gen<now-pd.Timedelta(days=120):continue
        for h in s['hourly']:
            t=pd.Timestamp(h['target']);a=actual.get(t,np.nan)
            if h['price_eligible'] and t+pd.Timedelta(hours=2)<=now and np.isfinite(a):
                rows.append(dict(h,origin=s['origin'],actual=float(a)))
    d=pd.DataFrame(rows)
    report={'updated':now.isoformat(),'status':'collecting','by_lead':{},'note':'Paired scores on genuinely pre-publication, settled hourly prices. Same public-input price model; only the forecast wind and its derived shape change. Scores at fixed 0.5 are uncalibrated. No production change.'}
    for l in range(1,6):
        q=d[d.lead==l] if len(d) else d
        # Include only days with an actual operator input, and keep unchanged
        # hours of those days: wind day shape may affect every hour.
        if len(q):
            active=q.groupby(['origin','date']).fingrid_weight.transform('max')>0
            pair=q[active]
        else:pair=q
        a=score(pair,'own_price','own_risk20');b=score(pair,'hybrid_price','hybrid_risk20')
        report['by_lead'][str(l)]={'all_eligible_n':len(q),'paired_operator_day':{'own':a,'hybrid':b},'review_sample_available':bool(a['origins']>=30 and a['days']>=30 and a['spike_days']>=10)}
    if all(report['by_lead'][str(l)]['review_sample_available'] for l in (1,2)):report['status']='review_sample_available'
    return report

def publish():
    start=pd.Timestamp.now(tz='UTC');origin=start.tz_localize(None).normalize();name=f'{origin.date()}.json'
    w=json.loads((WIND_SNAPS/name).read_text());wg=validate_snapshot(w)
    if wg>start:raise ValueError('Wind snapshot is in future')
    actual,daily=prior_prices(load_prices("history/prices.csv",start,refresh=True),start)
    latest=daily.loc[:origin-pd.Timedelta(days=1)].last_valid_index()
    if latest is None or (origin-latest).days>2:raise ValueError('Missing settled price history')
    snap=SNAPS/name
    if not snap.exists():
        if json.loads(CONFIG.read_text())['short_model']!=SELECTED:raise ValueError('Own model version changed; review price experiment')
        restore_weather();restore_bootstrap()
        obs=hourly_actual('history/wind_power.csv');obs=obs[obs.index+pd.Timedelta(hours=3)<=start]
        wind=short_frame(load_regional(),obs);wind=wind[wind.origin<=origin]
        oof=oof_own(wind[wind.origin<origin]);history=price_frame(oof,actual,daily)
        point,risk,n=train(history,origin)
        q=price_frame(wind[(wind.origin==origin)&(wind.exact_run==1)],actual,daily)
        h=pd.DataFrame(w['hourly']);h['target']=pd.to_datetime(h.target,utc=True)
        q=q.merge(h[['target','own_mw','wind_mw']],on='target',validate='one_to_one').sort_values('target')
        if len(q)!=len(h):raise ValueError('Missing exact price weather')
        q['hybrid_mw']=q.wind_mw
        own,orisk=forecasts(q,point,risk,'own_mw');hybrid,hrisk=forecasts(q,point,risk,'hybrid_mw')
        gen=pd.Timestamp.now(tz='UTC');rows=[]
        for i,row in enumerate(w['hourly']):
            rows.append({**{k:row[k] for k in ('target','date','lead','own_mw','wind_mw','fingrid_weight')},
            'own_price':float(own[i]),'hybrid_price':float(hybrid[i]),'own_risk20':float(orisk[i]),'hybrid_risk20':float(hrisk[i]),
            'price_eligible':bool(row['price_eligible'] and gen<=cutoff(row['date']))})
        s={'origin':w['origin'],'generated_at':gen.isoformat(),'wind_generated_at':w['generated_at'],'version':VERSION,'training_rows':n,'hourly':rows,'note':'Independent public-input research model, not the current dashboard or private classified-outage model.'}
        validate(s,w);snap.parent.mkdir(parents=True,exist_ok=True)
        with snap.open('x') as f:json.dump(s,f,indent=2,allow_nan=False);f.write('\n')
        print('Archived wind price pair',len(rows),'eligible',sum(r['price_eligible'] for r in rows),flush=True)
    else:validate(json.loads(snap.read_text()),w);print('Retaining immutable price pair',flush=True)
    save(OUT,evaluate(actual,pd.Timestamp.now(tz='UTC')))

if __name__=='__main__':publish()
