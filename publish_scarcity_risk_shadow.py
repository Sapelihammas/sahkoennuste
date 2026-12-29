"""Public-input prospective scarcity and price risk comparison.
No private UMM, commercial data, or model artifacts. No backdated snapshots.
Price scores are uncalibrated; production dashboard never reads this archive.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from forecast_extended import VAT,TZ
from wind_hybrid_model import short_frame,load_regional,save,LOW
from low_wind_model import LOWER,oof as point_oof
from scarcity_risk_model import RAW,PROB,RISK_FEATURES,FS,oof as risk_oof,live,score as wind_score,add_risk_features
from publish_low_wind_shadow import SNAPS as LOW_SNAPS,validate as validate_low,price_features as lower_features,LOW_FS
from collect_regional_wind_weather import expected,restore_bootstrap
from evaluate_wind_forecast import hourly_actual
from publish_wind_hybrid_shadow import restore_weather,cutoff
from train_weather_challenger import load_prices,prior_prices,model_weights
from wind_price_shadow import FEATURES as BASE_FEATURES,price_frame,wind_features
from residual_demand_research import hourly_mw
from ensemble_research import event_metrics,risk_threshold

SNAPS=Path('evaluation/scarcity_risk_shadow/snapshots');OUT=Path('evaluation/scarcity_risk_shadow_evaluation.json')
VERSION='scarcity_probability_v1'
LOAD='predicted_load_mw';NET='predicted_net_load_mw'
LOAD_FS=['temp_mean','day_temp_mean','hour_sin','hour_cos','weekday','weekend','holiday','season_sin','season_cos','lead']
PRICE_FS=BASE_FEATURES+[LOAD,NET]
ADDED=RISK_FEATURES+LOW_FS+['probability_weighted_net_load_mw']

def fit_load(d,cut):
    tr=d[(d.date<cut)&d.load_actual.notna()]
    if tr.date.nunique()<180:raise ValueError('Insufficient historical load dates')
    m=HistGradientBoostingRegressor(max_iter=90,learning_rate=.07,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=4,early_stopping=False,random_state=42)
    m.fit(tr[LOAD_FS],tr.load_actual,sample_weight=model_weights(tr));return m

def load_oof(d):
    z=d.copy();z[LOAD]=np.nan;blocks=z.origin.dt.to_period('Q').dt.start_time
    for start in sorted(blocks.unique()):
        if z.loc[(z.date<start)&z.load_actual.notna(),'date'].nunique()<180:continue
        idx=blocks==start;z.loc[idx,LOAD]=np.maximum(fit_load(z,start).predict(z.loc[idx,LOAD_FS]),0)
    return z

def design(d,candidate):
    z=lower_features(d,'own_mw',True) if candidate else wind_features(d,'own_mw')
    z[NET]=z[LOAD]-z.wind_mw
    if candidate:
        z=add_risk_features(z);z['probability_weighted_net_load_mw']=z[PROB]*z[NET].clip(lower=0)
    return z.loc[d.index]

def fit_price_risk(tr,candidate):
    z=design(tr,candidate);fs=PRICE_FS+(ADDED if candidate else [])
    y=(z.actual.to_numpy()*VAT>=20).astype(int)
    if np.min(np.bincount(y,minlength=2))<100:raise ValueError('Insufficient historical price spikes')
    m=HistGradientBoostingClassifier(max_iter=120,learning_rate=.055,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=5,random_state=42,early_stopping=False)
    m.fit(z[fs],y,sample_weight=model_weights(z));return m

def predict_pair(hist,q,origin):
    # Fit both thresholds on earlier exact-vintage predictions, then train
    # final heads through the previous completed day. No test tuning.
    split=origin-pd.Timedelta(days=60)
    tr=hist[hist.date<split]
    val=hist[(hist.exact_run==1)&(hist.origin>=split)&(hist.date<origin)]
    if val.date.nunique()<30:raise ValueError('Insufficient price validation days')
    out={}
    for name,candidate in [('control',False),('scarcity',True)]:
        fs=PRICE_FS+(ADDED if candidate else [])
        risk_val=fit_price_risk(tr,candidate).predict_proba(design(val,candidate)[fs])[:,1]
        threshold=risk_threshold((val.actual.to_numpy()*VAT>=20).astype(int),risk_val)
        # design() preserves row index and sorted origin/target from price_frame;
        # explicitly reindex order before all comparisons.
        m=fit_price_risk(hist,candidate);risk=m.predict_proba(design(q,candidate)[fs])[:,1]
        out[name]=(risk,float(threshold))
    return out

def validate(s):
    origin=pd.Timestamp(s['origin']);gen=pd.Timestamp(s['generated_at']).tz_convert('UTC');parent=pd.Timestamp(s['source_generated_at']).tz_convert('UTC')
    if origin.tzinfo is not None or not origin.tz_localize('UTC')+pd.Timedelta(hours=8)<=parent<=gen or gen.date()!=origin.date():raise ValueError('Incorrect snapshot date')
    if s['version']!=VERSION:raise ValueError('Unknown version')
    if not pd.DatetimeIndex(pd.to_datetime([h['target'] for h in s['hourly']],utc=True)).equals(expected(origin)):raise ValueError('Incomplete forecast')
    if any(not 0<=s['thresholds'][k]<=1 for k in ('control','scarcity')):raise ValueError('Invalid risk threshold')
    for h in s['hourly']:
        date=pd.Timestamp(h['target']).tz_convert(TZ).tz_localize(None).normalize()
        if h['date']!=str(date.date()) or h['lead']!=(date-origin).days or h['price_eligible']!=bool(gen<=cutoff(date)):raise ValueError('Incorrect timing')
        if not all(np.isfinite(h[k]) and 0<=h[k]<=1 for k in (RAW,PROB,'control_risk20','scarcity_risk20')):raise ValueError('Invalid risk')
        if not all(np.isfinite(h[k]) and h[k]>=0 for k in ('own_mw',LOWER,LOAD)):raise ValueError('Invalid MW')
    return gen

def price_score(q,model):
    if not len(q):return {'n':0,'origins':0,'days':0,'event_days':0}
    p=q[model+'_risk20'].to_numpy();y=(q.actual.to_numpy()*VAT>=20).astype(int)
    m=event_metrics(y,p,.5);a=p>=q[model+'_threshold'].to_numpy()
    tp=int((a&(y==1)).sum());fp=int((a&(y==0)).sum());fn=int((~a&(y==1)).sum())
    m.update({'alerts':int(a.sum()),'true_positive':tp,'false_positive':fp,'false_negative':fn,'precision':float(tp/(tp+fp)) if tp+fp else None,'recall':float(tp/(tp+fn)) if tp+fn else None,
              'origins':int(q.origin.nunique()),'days':int(q.date.nunique()),'event_days':int(q.loc[y==1,'date'].nunique()),'note':'Alerts use each snapshot threshold chosen on earlier validation. Scores are not calibrated price probabilities.'})
    return m

def evaluate(obs,prices,now,root=SNAPS):
    ws=[];ps=[]
    for p in sorted(Path(root).glob('????-??-??.json')):
        s=json.loads(p.read_text());gen=validate(s)
        if p.stem!=s['origin'] or gen>now:raise ValueError('Invalid archive')
        if gen<now-pd.Timedelta(days=120):continue
        for h in s['hourly']:
            t=pd.Timestamp(h['target']);w=obs.get(t,np.nan);a=prices.get(t,np.nan)
            row=dict(h,origin=pd.Timestamp(s['origin']),date=pd.Timestamp(h['date']),control_threshold=s['thresholds']['control'],scarcity_threshold=s['thresholds']['scarcity'])
            if gen<t and t+pd.Timedelta(hours=3)<=now and np.isfinite(w):ws.append(dict(row,actual=float(w)))
            if h['price_eligible'] and t+pd.Timedelta(hours=2)<=now and np.isfinite(a):ps.append(dict(row,actual=float(a)))
    wind=pd.DataFrame(ws);price=pd.DataFrame(ps);r={'updated':now.isoformat(),'status':'collecting','by_lead':{},'note':'Actual timestamps only. Public forecast load/wind/price context, no outage or full import-capacity information. Calibrated low-wind estimate and uncalibrated price risk score.'}
    for l in ['all',1,2,3,4,5]:
        w=wind if l=='all' or not len(wind) else wind[wind.lead==l];p=price if l=='all' or not len(price) else price[price.lead==l]
        wm={k:wind_score(w,k,.5) if len(w) else {'n':0,'event_days':0,'origins':0,'days':0} for k in (RAW,PROB)}
        pm={k:price_score(p,k) for k in ('control','scarcity')}
        ready=lambda m:m['origins']>=30 and m['days']>=30 and m['event_days']>=10
        r['by_lead'][str(l)]={'wind':wm,'price':pm,'wind_review_sample_available':bool(ready(wm[PROB])),'price_review_sample_available':bool(ready(pm['control']))}
    if all(r['by_lead'][str(l)]['wind_review_sample_available'] and r['by_lead'][str(l)]['price_review_sample_available'] for l in (1,2)):r['status']='review_sample_available'
    return r

def build(origin,source,obs,consumption,actual,daily,dry_run=False):
    restore_weather();restore_bootstrap()
    d=short_frame(load_regional(),obs);d=d[d.origin<=origin]
    q=d[(d.origin==origin)&(d.exact_run==1)].sort_values('target').copy()
    if not pd.DatetimeIndex(q.target).equals(expected(origin)):raise ValueError('Missing source weather hours')
    parent=pd.DataFrame(source['hourly']);parent['target']=pd.to_datetime(parent.target,utc=True)
    q=q.merge(parent[['target','own_mw',LOWER]],on='target',validate='one_to_one').sort_values('target')
    if len(q)!=len(parent):raise ValueError('Source grid mismatch')
    past=d[d.origin<origin]
    hist=risk_oof(point_oof(past,['own_mw',LOWER]))
    q=live(q,hist,origin)
    # Price_frame overwrites wind actual with price label only after wind fitting.
    h=price_frame(hist,actual,daily);q=price_frame(q,actual,daily)
    h['load_actual']=consumption.reindex(h.target).to_numpy();h=load_oof(h)
    q[LOAD]=np.maximum(fit_load(h,origin).predict(q[LOAD_FS]),0)
    h=h[(h.date<origin)&h.actual.notna()&h.recent7.notna()&h.recent30.notna()].dropna(subset=['own_mw',LOWER,PROB,LOAD]).sort_values(['origin','target'])
    q=q.sort_values(['origin','target'])
    pairs=predict_pair(h,q,origin);return q,pairs,len(h)

def publish(dry_origin=None):
    start=pd.Timestamp.now(tz='UTC');origin=pd.Timestamp(dry_origin) if dry_origin else start.tz_localize(None).normalize();name=f'{origin.date()}.json'
    if not dry_origin and start.hour<8:raise ValueError('Wait for actual forecast issue')
    source=json.loads((LOW_SNAPS/name).read_text());source_time=validate_low(source)
    if source_time>start:raise ValueError('Source in future')
    snap=SNAPS/name
    obs=hourly_actual('history/wind_power.csv');obs=obs[obs.index+pd.Timedelta(hours=3)<=start]
    actual,daily=prior_prices(load_prices('history/prices.csv',start,refresh=True),start)
    if not dry_origin and snap.exists():
        validate(json.loads(snap.read_text()));save(OUT,evaluate(obs,actual,start));print('Retaining immutable snapshot',flush=True);return
    consumption=hourly_mw('history/consumption.csv');consumption=consumption[consumption.index+pd.Timedelta(hours=3)<=start]
    if not dry_origin:
        for name_,series in [('wind',obs),('consumption',consumption)]:
            if series.last_valid_index() is None or start-series.last_valid_index()>pd.Timedelta(hours=96):raise ValueError('Stale '+name_)
        latest=daily.loc[:origin-pd.Timedelta(days=1)].last_valid_index()
        if latest is None or (origin-latest).days>2:raise ValueError('Stale price history')
    # For reconstruction, limit known measurements and price context to the
    # start of the historical issue; never archive this as a real forecast.
    if dry_origin:
        t=origin.tz_localize(TZ).tz_convert('UTC')
        obs=obs[obs.index<t];consumption=consumption[consumption.index<t];actual=actual[actual.index<t];daily=daily[daily.index<origin]
    q,pairs,n=build(origin,source,obs,consumption,actual,daily,bool(dry_origin))
    if dry_origin:
        print('DRY RUN ONLY; no archive',len(q),'hours',n,'training rows','thresholds',{k:a[1] for k,a in pairs.items()},flush=True);return
    gen=pd.Timestamp.now(tz='UTC');rows=[]
    for i,h in enumerate(q.itertuples()):
        rows.append({'target':h.target.isoformat(),'date':str(h.date.date()),'lead':int(h.lead),'price_eligible':bool(gen<=cutoff(h.date)),
                     **{k:float(getattr(h,k)) for k in (RAW,PROB,'own_mw',LOWER,LOAD)},
                     **{k+'_risk20':float(a[0][i]) for k,a in pairs.items()}})
    s={'origin':str(origin.date()),'version':VERSION,'generated_at':gen.isoformat(),'source_generated_at':source['generated_at'],'training_rows':n,'wind_calibration_days':int(q.wind_calibration_days.iloc[0]),
       'thresholds':{k:a[1] for k,a in pairs.items()},'hourly':rows}
    validate(s);snap.parent.mkdir(parents=True,exist_ok=True)
    with snap.open('x') as out:json.dump(s,out,indent=2,allow_nan=False);out.write('\n')
    save(OUT,evaluate(obs,actual,gen));print('Archived scarcity risk',len(rows),'eligible',sum(h['price_eligible'] for h in rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dry-run-origin');a=p.parse_args();publish(a.dry_run_origin)
