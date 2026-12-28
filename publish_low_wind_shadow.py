"""Prospective scarce-wind and price risk hypotheses, public weather inputs.
First actual snapshot per origin. No backfill or production promotion.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from forecast_extended import VAT,TZ
from wind_hybrid_model import short_frame,load_regional,select_train,predict,save,expected_hours,LOW
from low_wind_model import FS,WEIGHTS,LOWER,QUANTILE,fit_candidates,oof,lower_bound,point_score,quantile_score
from collect_regional_wind_weather import expected,restore_bootstrap
from evaluate_wind_forecast import hourly_actual
from publish_wind_hybrid_shadow import SNAPS as WIND_SNAPS,validate_snapshot,restore_weather,cutoff
from train_weather_challenger import load_prices,prior_prices,model_weights,fit
from wind_price_shadow import FEATURES as BASE_FEATURES,price_frame,wind_features,score

CONFIG=Path('evaluation/low_wind_config.json')
SNAPS=Path('evaluation/low_wind_shadow/snapshots');OUT=Path('evaluation/low_wind_shadow_evaluation.json')
LOW_FS=['wind_q20_mw','wind_downside_mw','wind_q20_day_min_mw']
PRICE_NAMES=('own','scarce','scarce_q20')

def price_features(d,point_col,use_lower):
    z=wind_features(d,point_col)
    if use_lower:
        z['wind_q20_mw']=lower_bound(z[LOWER],z.wind_mw)
        z['wind_downside_mw']=z.wind_mw-z.wind_q20_mw
        g=z.groupby(['origin','date']).wind_q20_mw
        complete=(g.transform('count')==expected_hours(z.date))&(g.transform('size')==expected_hours(z.date))
        z['wind_q20_day_min_mw']=g.transform('min').where(complete)
    return z

def fit_price(tr,point_col,use_lower):
    z=price_features(tr,point_col,use_lower);fs=BASE_FEATURES+(LOW_FS if use_lower else [])
    point=fit(z,fs,'absolute_error')
    y=(z.actual.to_numpy()*VAT>=20).astype(int)
    if np.min(np.bincount(y,minlength=2))<100:raise ValueError('Insufficient spike examples')
    risk=HistGradientBoostingClassifier(max_iter=120,learning_rate=.055,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=5,random_state=42,early_stopping=False)
    risk.fit(z[fs],y,sample_weight=model_weights(z));return point,risk

def price_predictions(tr,q,selected):
    result={}
    for name,col,lower in [('own','own_mw',False),('scarce',selected,False),('scarce_q20',selected,True)]:
        point,risk=fit_price(tr,col,lower);z=price_features(q,col,lower);fs=BASE_FEATURES+(LOW_FS if lower else [])
        result[name+'_price']=point.predict(z[fs])*VAT;result[name+'_risk20']=risk.predict_proba(z[fs])[:,1]
    return result

def validate(s):
    origin=pd.Timestamp(s['origin']);gen=pd.Timestamp(s['generated_at']).tz_convert('UTC');wg=pd.Timestamp(s['wind_source_generated_at']).tz_convert('UTC')
    if not origin.tzinfo is None or gen.date()!=origin.date() or wg.date()!=origin.date() or not origin.tz_localize('UTC')+pd.Timedelta(hours=8)<=wg<=gen:raise ValueError('Invalid creation timestamps')
    if s['selected'] not in WEIGHTS:raise ValueError('Unknown point forecast')
    if not pd.DatetimeIndex(pd.to_datetime([h['target'] for h in s['hourly']],utc=True)).equals(expected(origin)):raise ValueError('Incomplete hour grid')
    for h in s['hourly']:
        date=pd.Timestamp(h['target']).tz_convert(TZ).tz_localize(None).normalize()
        if str(date.date())!=h['date'] or (date-origin).days!=h['lead'] or h['price_eligible']!=bool(gen<=cutoff(date)):raise ValueError('Invalid timing or price cutoff')
        if not np.isfinite([h[k] for k in [*WEIGHTS,LOWER,'wind_q20_mw']]).all() or min(h[k] for k in [*WEIGHTS,LOWER])<0:raise ValueError('Invalid wind values')
        if not 0<=h['wind_q20_mw']<=h[s['selected']] or not np.isclose(h['wind_q20_mw'],min(h[LOWER],h[s['selected']])):raise ValueError('Inconsistent lower estimate')
        for k in PRICE_NAMES:
            if not np.isfinite(h[k+'_price']) or not 0<=h[k+'_risk20']<=1:raise ValueError('Invalid price prediction')
    return gen

def evaluation(obs,actual,now,root=SNAPS):
    ws=[];ps=[]
    for p in sorted(Path(root).glob('????-??-??.json')):
        s=json.loads(p.read_text());gen=validate(s)
        if p.stem!=s['origin'] or gen>now:raise ValueError('Invalid snapshot archive')
        if gen<now-pd.Timedelta(days=120):continue
        origin=pd.Timestamp(s['origin'])
        for h in s['hourly']:
            t=pd.Timestamp(h['target']);w=obs.get(t,np.nan);a=actual.get(t,np.nan)
            row=dict(h,origin=origin,date=pd.Timestamp(h['date']))
            if gen<t and t+pd.Timedelta(hours=3)<=now and np.isfinite(w):ws.append(dict(row,actual=float(w)))
            if h['price_eligible'] and t+pd.Timedelta(hours=2)<=now and np.isfinite(a):ps.append(dict(row,actual=float(a)))
    wind=pd.DataFrame(ws);price=pd.DataFrame(ps);report={'updated':now.isoformat(),'status':'collecting','by_lead':{},'note':'Real creation times, matched first issue forecasts only. 20th quantile is an estimated lower production value, no guaranteed coverage. Price scores at fixed 0.5 are uncalibrated. Separate public-input price models, no UMM or capacity data, no production change.'}
    for l in ['all',1,2,3,4,5]:
        w=wind if l=='all' or not len(wind) else wind[wind.lead==l];p=price if l=='all' or not len(price) else price[price.lead==l]
        wm={k:point_score(w,k) if len(w) else {'n':0} for k in WEIGHTS}
        q=quantile_score(w,w.wind_q20_mw) if len(w) else {'n':0}
        pm={k:score(p,k+'_price',k+'_risk20') for k in PRICE_NAMES}
        low_days=int(w.loc[w.actual<=LOW,'date'].nunique()) if len(w) else 0
        wind_ready=bool(len(w) and w.origin.nunique()>=30 and w.date.nunique()>=30 and low_days>=10)
        m=pm['own'];price_ready=bool(m['origins']>=30 and m['days']>=30 and m['spike_days']>=10)
        report['by_lead'][str(l)]={'wind':wm,'lower_quantile':q,'price':pm,'low_wind_days':low_days,'wind_review_sample_available':wind_ready,'price_review_sample_available':price_ready}
    if all(report['by_lead'][str(l)]['wind_review_sample_available'] and report['by_lead'][str(l)]['price_review_sample_available'] for l in (1,2)):report['status']='review_sample_available'
    return report

def publish():
    start=pd.Timestamp.now(tz='UTC');origin=start.tz_localize(None).normalize();name=f'{origin.date()}.json'
    w=json.loads((WIND_SNAPS/name).read_text());wg=validate_snapshot(w)
    if wg>start:raise ValueError('Wind source in future')
    cfg=json.loads(CONFIG.read_text());selected=cfg['selected_on_validation']
    if selected not in WEIGHTS or cfg['quantile']!=QUANTILE:raise ValueError('Unsupported configuration')
    obs=hourly_actual('history/wind_power.csv');obs=obs[obs.index+pd.Timedelta(hours=3)<=start]
    if obs.last_valid_index() is None or start-obs.last_valid_index()>pd.Timedelta(hours=72):raise ValueError('Stale wind history')
    actual,daily=prior_prices(load_prices('history/prices.csv',start,refresh=True),start)
    latest=daily.loc[:origin-pd.Timedelta(days=1)].last_valid_index()
    if latest is None or (origin-latest).days>2:raise ValueError('Stale price history')
    snap=SNAPS/name
    if not snap.exists():
        restore_weather();restore_bootstrap()
        d=short_frame(load_regional(),obs);d=d[d.origin<=origin]
        q=d[(d.origin==origin)&(d.exact_run==1)].sort_values('target').copy()
        if not pd.DatetimeIndex(q.target).equals(expected(origin)):raise ValueError('Missing source weather hours')
        for k,m in fit_candidates(select_train(d,origin,180)).items():q[k]=predict(m,q,FS)
        q['wind_q20_mw']=lower_bound(q[LOWER],q[selected])
        # Training of public price models uses matched, chronological own OOF
        # predictions. The genuine operator blend remains a separate experiment.
        names=list(dict.fromkeys(['own_mw',selected,LOWER]))
        hist=price_frame(oof(d[d.origin<origin],names),actual,daily)
        hist=hist[(hist.date<origin)&hist.actual.notna()&hist.recent7.notna()&hist.recent30.notna()].dropna(subset=names)
        if hist.date.nunique()<180:raise ValueError('Insufficient price training days')
        q=price_frame(q,actual,daily).sort_values('target')
        prices=price_predictions(hist,q,selected)
        gen=pd.Timestamp.now(tz='UTC');rows=[]
        for i,h in enumerate(q.itertuples()):
            rows.append({'target':h.target.isoformat(),'date':str(h.date.date()),'lead':int(h.lead),'price_eligible':bool(gen<=cutoff(h.date)),
                 **{k:float(getattr(h,k)) for k in [*WEIGHTS,LOWER,'wind_q20_mw']},
                 **{k:float(v[i]) for k,v in prices.items()}})
        s={'origin':str(origin.date()),'generated_at':gen.isoformat(),'wind_source_generated_at':w['generated_at'],'version':cfg['version'],'selected':selected,'training_rows':len(hist),'hourly':rows}
        validate(s);snap.parent.mkdir(parents=True,exist_ok=True)
        with snap.open('x') as out:json.dump(s,out,indent=2,allow_nan=False);out.write('\n')
        print('Archived low-wind research predictions',len(rows),'price eligible',sum(h['price_eligible'] for h in rows),flush=True)
    else:validate(json.loads(snap.read_text()));print('Retaining immutable low-wind snapshot',flush=True)
    save(OUT,evaluation(obs,actual,pd.Timestamp.now(tz='UTC')))

if __name__=='__main__':publish()
