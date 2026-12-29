"""Private genuine future Sweden-surplus risk comparison, weather/price control.
This is a NEW paired public-weather control design, not the previously tested
private-outage model. No data, private forecasts, or models published.
Whole-day snapshots are immutable; eligibility is determined before price publication.
"""
import argparse,json,hashlib,gzip,urllib.parse,urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from forecast_extended import VAT,TZ
from collect_esett_sweden import ROOT,GROUPS
from swedish_surplus_model import attach_lags,features,PREDICTIONS,SURPLUS,MODELS,DELAY,attach_price
from collect_gfs_runs import fetch_run,CITIES,VARIABLES,TEMP_WEIGHTS,WIND_WEIGHTS,URL,COLS as FI_WEATHER_COLS
from collect_nordic_weather import exact as nordic_exact,POINTS,aggregate as nordic_aggregate,FEATURES as NORDIC_WEATHER_COLS
from train_weather_challenger import frames,prior_prices,load_prices,model_weights,split
from train_nordic_weather_shadow import attach,FEATURES
from regional_wind_research import BASE_CACHE
from jao_capacity_research import PREP,ISSUE
from swedish_surplus_research import OOF
from spike_price_research import risk_fit,label
from ensemble_research import risk_threshold,event_metrics
from scarcity_risk_research import budget_threshold
from wind_hybrid_model import save
from publish_wind_hybrid_shadow import cutoff

SNAPS=ROOT/'prospective_weather_control'
REPORT=ROOT/'prospective_evaluation.json'
VERSION='sweden_surplus_public_weather_pair_v1'
ADDED=[*PREDICTIONS,*SURPLUS,'se_surplus_forecast_mw']

def expected(origin):
    start=(origin+pd.Timedelta(days=1)).tz_localize(TZ);stop=(origin+pd.Timedelta(days=6)).tz_localize(TZ)
    return pd.date_range(start,stop,freq='h',inclusive='left').tz_convert('UTC')

def validate(s):
    if s['version']!=VERSION:raise ValueError('Wrong model version')
    origin=pd.Timestamp(s['origin']);generated=pd.Timestamp(s['generated_at']).tz_convert('UTC')
    if origin.tzinfo is not None or generated<origin.tz_localize('UTC')+pd.Timedelta(hours=8) or generated.tz_convert(TZ).tz_localize(None).normalize()!=origin:raise ValueError('Invalid real issue time')
    if pd.Timestamp(s['training_through'])>=origin:raise ValueError('Training includes issue/future')
    expected_run=origin.tz_localize('UTC')-pd.Timedelta(hours=6 if s['weather_fallback'] else 0)
    if pd.Timestamp(s['weather_run']).tz_convert('UTC')!=expected_run:raise ValueError('Weather vintage mismatch')
    rows=s['hourly'];grid=pd.DatetimeIndex(pd.to_datetime([h['target'] for h in rows],utc=True))
    if not grid.equals(expected(origin)):raise ValueError('Incomplete real forecast grid')
    for k in ('control','sweden'):
        if not np.isfinite(s['thresholds'][k]) or not 0<=s['thresholds'][k]<=1:raise ValueError('Invalid threshold')
    for h,t in zip(rows,grid):
        date=t.tz_convert(TZ).tz_localize(None).normalize()
        if h['lead']!=(date-origin).days or h['date']!=str(date.date()) or h['eligible']!=bool(generated<=cutoff(date)):raise ValueError('Invalid target eligibility')
        if not all(np.isfinite(h[k]) and 0<=h[k]<=1 for k in ('control_risk20','sweden_risk20')):raise ValueError('Invalid risk score')
    return generated

def exact_fallback_pair(origin):
    """Use one explicitly older GFS vintage for both weather inputs.
    The previous 18 UTC run is six hours older than today's missing 00 UTC
    run, never silently relabelled as today's 00 UTC archive.
    """
    run=origin.tz_localize('UTC')-pd.Timedelta(hours=6)
    stamp=run.strftime('%Y-%m-%dT%H:%M');times=expected(origin)
    def get(points,variables):
        args={'latitude':','.join(str(v[0]) for v in points.values()),'longitude':','.join(str(v[1]) for v in points.values()),
            'hourly':','.join(variables),'models':'gfs_global','wind_speed_unit':'ms','timezone':'GMT','forecast_days':8,'run':stamp}
        with urllib.request.urlopen(URL+'?'+urllib.parse.urlencode(args),timeout=90) as r:data=json.load(r)
        if not isinstance(data,list) or len(data)!=len(points):raise ValueError('Wrong fallback location count')
        for (lat,lon),x in zip(points.values(),data):
            if abs(x['latitude']-lat)>.75 or abs(x['longitude']-lon)>.75:raise ValueError('Fallback coordinates mismatch')
            if pd.Timestamp(x['hourly']['time'][0],tz='UTC')!=run:raise ValueError('Wrong fallback run')
        return data
    x=get(CITIES,VARIABLES);nx=get(POINTS,['temperature_2m','wind_speed_100m'])
    f,n=decode_fallback_weather(origin,x,nx,run)
    # Preserve private original receipts, not today's 00 run cache.
    p=ROOT/'prospective_weather_receipts';p.mkdir(parents=True,exist_ok=True)
    name=pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')+'.json.gz'
    (p/name).write_bytes(gzip.compress(json.dumps({'run':run.isoformat(),'received':pd.Timestamp.now(tz='UTC').isoformat(),'fi':x,'nordic':nx},separators=(',',':')).encode()))
    return f,n,run.isoformat(),name

def decode_fallback_weather(origin,x,nx,run):
    """Rebuild the same weather features from an original archived receipt."""
    times=expected(origin)
    if run!=origin.tz_localize('UTC')-pd.Timedelta(hours=6):raise ValueError('Wrong fallback vintage')
    for points,data in ((CITIES,x),(POINTS,nx)):
        if not isinstance(data,list) or len(data)!=len(points):raise ValueError('Wrong fallback location count')
        for (lat,lon),r in zip(points.values(),data):
            if abs(r['latitude']-lat)>.75 or abs(r['longitude']-lon)>.75:raise ValueError('Fallback coordinates mismatch')
            if pd.Timestamp(r['hourly']['time'][0],tz='UTC')!=run:raise ValueError('Wrong fallback run')
    mats={k:[] for k in VARIABLES}
    for v in x:
        d=pd.DataFrame(v['hourly']);d.index=pd.DatetimeIndex(pd.to_datetime(d.pop('time'),utc=True))
        if not times.isin(d.index).all() or not d.index.is_unique or v['hourly_units']['wind_speed_100m']!='m/s':raise ValueError('Bad fallback forecast grid')
        d=d.reindex(times)
        for k in VARIABLES:mats[k].append(d[k].to_numpy(float))
    t,w,solar=[np.array(mats[k]).T for k in VARIABLES]
    if not all(np.isfinite(v).all() for v in (t,w,solar)) or (w<0).any() or (w>80).any():raise ValueError('Incomplete fallback Finnish weather')
    power=np.clip((w**3-3**3)/(12**3-3**3),0,1);power[w>25]=0
    date=times.tz_convert(TZ).tz_localize(None).normalize()
    f=pd.DataFrame({'target':times,'lead':(date-origin).days,'temp':t@TEMP_WEIGHTS,'heating':np.maximum(17-t,0)@TEMP_WEIGHTS,
        'wind':w@WIND_WEIGHTS,'wind_proxy':power@WIND_WEIGHTS,'coastal_wind':w[:,2:4].mean(axis=1),'solar':solar@TEMP_WEIGHTS,'wind_spread':w.std(axis=1)})
    n=nordic_aggregate(nx,times)
    if not np.isfinite(n.drop(columns='target')).all().all():raise ValueError('Incomplete fallback Nordic weather')
    return f,n

def archive_exact_weather(origin,w,n,root=ROOT):
    """Store the exact aggregated feature input actually available today.
    No retrospective receipt-time reconstruction; retain the exact 1–5 day grid.
    """
    times=expected(origin)
    def small(d,cols):
        x=d.set_index('target').reindex(times).reset_index(names='target')[cols]
        if not np.isfinite(x.drop(columns='target')).all().all():raise ValueError('Missing exact weather features')
        return json.loads(x.to_json(orient='records',date_format='iso',double_precision=15))
    received=pd.Timestamp.now(tz='UTC');run=origin.tz_localize('UTC')
    if received<run+pd.Timedelta(hours=8) or received.tz_convert(TZ).tz_localize(None).normalize()!=origin:raise ValueError('Receipt does not belong to current issue day')
    s={'kind':'exact_00utc_feature_receipt','run':run.isoformat(),'received':received.isoformat(),'fi_features':small(w,FI_WEATHER_COLS),'nordic_features':small(n,['target']+NORDIC_WEATHER_COLS)}
    p=Path(root)/'prospective_weather_receipts';p.mkdir(parents=True,exist_ok=True)
    name=received.strftime('%Y%m%dT%H%M%S%fZ')+'.json.gz'
    with (p/name).open('xb') as f:f.write(gzip.compress(json.dumps(s,separators=(',',':'),allow_nan=False).encode()))
    return name

def decode_exact_weather(origin,s):
    if s.get('kind')!='exact_00utc_feature_receipt' or pd.Timestamp(s['run'])!=origin.tz_localize('UTC'):raise ValueError('Wrong exact weather issue')
    times=expected(origin)
    def grid(rows,cols):
        d=pd.DataFrame(rows);d.target=pd.to_datetime(d.target,utc=True)
        if set(d)!=set(cols) or not pd.DatetimeIndex(d.target).equals(times) or not np.isfinite(d.drop(columns='target')).all().all():raise ValueError('Incomplete exact weather receipt')
        return d[cols]
    w=grid(s['fi_features'],FI_WEATHER_COLS);n=grid(s['nordic_features'],['target']+NORDIC_WEATHER_COLS)
    if not (w.lead.to_numpy()==(times.tz_convert(TZ).tz_localize(None).normalize()-origin).days).all():raise ValueError('Invalid exact weather lead')
    return w,n

def live_sweden(q,origin):
    base=pd.read_pickle(BASE_CACHE)
    actual=pd.read_csv(ROOT/'sweden_hourly.csv',parse_dates=['target']);actual.target=pd.to_datetime(actual.target,utc=True)
    b=origin.to_period('Q').start_time;limit=b-pd.Timedelta(days=DELAY)
    # Use same conservative quarterly fit as prior OOF method, never use
    # later settlement values to fit earlier blocks.
    h=attach_lags(base[base.date<limit],actual)
    cols=[f'{g}_{k}_mw' for g in GROUPS for k in MODELS]
    h=h.merge(actual[['target',*cols]],on='target',validate='many_to_one').dropna(subset=cols)
    q=attach_lags(q,actual)
    if h.date.nunique()<90:raise ValueError('Insufficient MW training history')
    for g in GROUPS:
        for k in MODELS:
            fs=features(g,k);m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=65,learning_rate=.075,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=4,early_stopping=False,random_state=42)
            m.fit(h[fs],h[f'{g}_{k}_mw'],sample_weight=model_weights(h))
            q[f'{g}_{k}_forecast_mw']=np.maximum(0,m.predict(q[fs]))
        q[f'{g}_surplus_forecast_mw']=q[f'{g}_wind_forecast_mw']+q[f'{g}_nonwind_forecast_mw']-q[f'{g}_load_forecast_mw']
    q['se_surplus_forecast_mw']=q[SURPLUS].sum(axis=1,min_count=2)
    return q

def fit_pair(q,origin):
    d,*_=pd.read_pickle(PREP);p=pd.read_pickle(OOF)
    d=d.merge(p[['origin','target','exact_run',*ADDED]],on=['origin','target','exact_run'],validate='one_to_one')
    d=d[(d.date<origin)&d.actual.notna()].dropna(subset=ADDED)
    tr,v,_,_,_,_=split(d,ISSUE);cutoff_train=d.date.max()
    result={};budget=None
    for name,fs in [('control',FEATURES),('sweden',FEATURES+ADDED)]:
        pv=risk_fit(tr,fs,20).predict_proba(v[fs])[:,1]
        if name=='control':
            th=risk_threshold(label(v,20),pv);budget=int((pv>=th).sum())
        else:th=budget_threshold(pv,budget)
        final=risk_fit(d,fs,20).predict_proba(q[fs])[:,1]
        result[name]=(final,float(th))
        print('Prospective fit',name,'threshold',th,'validation alerts',int((pv>=th).sum()),flush=True)
    return result,str(cutoff_train.date()),len(d)

def historical_check():
    """Evaluate the exact public-weather shadow design on frozen earlier
    validation and inspected test pairs. No tuning on test outcomes."""
    from jao_capacity_research import risk
    d,bv,bt,*_=pd.read_pickle(PREP);p=pd.read_pickle(OOF)
    d=d.merge(p[['origin','target','exact_run',*ADDED]],on=['origin','target','exact_run'],validate='one_to_one').dropna(subset=ADDED)
    tr,v,tf,t,_,_=split(d,ISSUE)
    results={};budget=None
    for name,fs in [('control',FEATURES),('sweden',FEATURES+ADDED)]:
        pv=risk_fit(tr,fs,20).predict_proba(v[fs])[:,1]
        if name=='control':
            th=risk_threshold(label(v,20),pv);budget=int((pv>=th).sum())
        else:th=budget_threshold(pv,budget)
        pt=risk_fit(tf,fs,20).predict_proba(t[fs])[:,1]
        q=v[['origin','target','date','actual']].assign(risk20=pv).merge(bv[['origin','target']],on=['origin','target'],validate='one_to_one')
        r=t[['origin','target','date','actual']].assign(risk20=pt).merge(bt[['origin','target']],on=['origin','target'],validate='one_to_one')
        results[name]={'threshold':float(th),'matched_validation':risk(q,th),'matched_test':risk(r,th)}
        print('Public weather shadow historical check',name,results[name],flush=True)
    save(ROOT/'prospective_weather_control_historical.json',{'version':VERSION,'models':results,'note':'Historical exact 00 UTC vintages; previous-18 UTC fallback tracked separately prospectively. Not an untouched test or the private outage baseline.'})

def evaluate(actual,now,root=SNAPS):
    out=[]
    for p in sorted(Path(root).glob('????-??-??.json')):
        s=json.loads(p.read_text());gen=validate(s)
        if p.stem!=s['origin'] or gen>now:raise ValueError('Invalid snapshot archive')
        for h in s['hourly']:
            t=pd.Timestamp(h['target']);a=actual.get(t,np.nan)
            if h['eligible'] and t+pd.Timedelta(hours=2)<=now and np.isfinite(a):
                out.append({**h,'origin':s['origin'],'actual':float(a),'control_threshold':s['thresholds']['control'],'sweden_threshold':s['thresholds']['sweden']})
    d=pd.DataFrame(out);report={'updated_at':now.isoformat(),'status':'collecting','by_lead':{},'snapshots':len(list(Path(root).glob('????-??-??.json')))}
    for l in ['all',1,2,3,4,5]:
        q=d if l=='all' or d.empty else d[d.lead==l]
        metrics={}
        for name in ('control','sweden'):
            if q.empty:metrics[name]={'n':0,'origins':0,'days':0,'event_days':0}
            else:
                y=label(q,20);prob=q[name+'_risk20'].to_numpy();alerts=prob>=q[name+'_threshold'].to_numpy();tp=int((alerts&(y==1)).sum());fp=int((alerts&(y==0)).sum());fn=int((~alerts&(y==1)).sum())
                m=event_metrics(y,prob,.5);m.update(alerts=int(alerts.sum()),true_positive=tp,false_positive=fp,false_negative=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,origins=int(q.origin.nunique()),days=int(q.date.nunique()),event_days=int(q.loc[y==1,'date'].nunique()))
                metrics[name]=m
        c=metrics['control'];report['by_lead'][str(l)]={**metrics,'sample_ready':c['origins']>=30 and c['days']>=30 and c['event_days']>=10}
    if all(report['by_lead'][str(l)]['sample_ready'] for l in (1,2)):report['status']='review_sample_available'
    return report

def publish(score_only=False,use_fallback=False):
    started=pd.Timestamp.now(tz='UTC');origin=started.tz_convert(TZ).tz_localize(None).normalize()
    snap=SNAPS/f'{origin.date()}.json'
    raw=load_prices('history/prices.csv',started,refresh=True);actual,daily=prior_prices(raw,started)
    if score_only or snap.exists():
        save(REPORT,evaluate(actual,started));print('Private prospective evaluation',flush=True);return
    if started<origin.tz_localize('UTC')+pd.Timedelta(hours=8):raise ValueError('Wait until actual 08 UTC issue')
    if started>=cutoff(origin+pd.Timedelta(days=5)):raise ValueError('All prior price cutoffs passed')
    latest=daily.loc[:origin-pd.Timedelta(days=1)].last_valid_index()
    if latest is None or latest!=origin-pd.Timedelta(days=1):raise ValueError('Missing previous completed price day')
    # Fetch exact original 00 UTC forecast only. After the run is complete,
    # actual generation timestamp—not the nominal issue—governs eligibility.
    if use_fallback:w,n,vintage,receipt=exact_fallback_pair(origin)
    else:
        w,n,vintage=fetch_run(origin),nordic_exact(origin),origin.tz_localize('UTC').isoformat()
        receipt=archive_exact_weather(origin,w,n)
    w['origin']=origin;w['exact_run']=1;n['origin']=origin;n['exact_run']=1
    q,long=frames(w,actual,daily);q,_,_=attach(q,long,w,n)
    q=q.sort_values('target')
    if not pd.DatetimeIndex(q.target).equals(expected(origin)):raise ValueError('Missing live weather grid')
    q=live_sweden(q,origin);print('Live Swedish MW estimates prepared',flush=True)
    pair,through,ntrain=fit_pair(q,origin)
    generated=pd.Timestamp.now(tz='UTC')
    rows=[]
    for i,r in enumerate(q.itertuples()):
        rows.append({'target':r.target.isoformat(),'date':str(r.date.date()),'lead':int(r.lead),'eligible':bool(generated<=cutoff(r.date)),
                     **{k+'_risk20':float(p[0][i]) for k,p in pair.items()}})
    s={'version':VERSION,'origin':str(origin.date()),'generated_at':generated.isoformat(),'training_through':through,'training_rows':ntrain,
       'weather_run':vintage,'weather_fallback':bool(use_fallback),'weather_receipt':receipt,'thresholds':{k:v[1] for k,v in pair.items()},'hourly':rows,
       'note':'Private prospective public-weather control (no private notice model); first actual forecast only; no automatic adoption.'}
    validate(s)
    snap.parent.mkdir(parents=True,exist_ok=True)
    with snap.open('x') as f:json.dump(s,f,indent=2,allow_nan=False);f.write('\n')
    save(REPORT,evaluate(actual,generated))
    print('Archived actual private forecast',s['generated_at'],'hours',len(rows),'eligible',sum(h['eligible'] for h in rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--score-only',action='store_true');p.add_argument('--previous-18utc-fallback',action='store_true');p.add_argument('--historical-check',action='store_true');a=p.parse_args();
    if a.historical_check:historical_check()
    else:publish(a.score_only,a.previous_18utc_fallback)
