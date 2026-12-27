"""Separate weather-only price-tail shadow; no UMM inputs, no user alerts.
Use frozen validation choice as research hypothesis even though it failed the
historical gate. Base is the current same-issue ensemble shadow, not V2 UI.
"""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from forecast_extended import VAT,TZ
from ensemble_research import prepare,event_metrics
from train_weather_challenger import save_json
from train_nordic_weather_shadow import FEATURES
from spike_price_research import predictors,correction,price_metrics,qualifies
from publish_ensemble_shadow import aware,snapshot
from evaluate_weather_challenger import read,published_cutoff,target_date

OUTPUT=Path('docs/forecast-spike-price-shadow.json')
EVALUATION=Path('docs/forecast-spike-price-shadow-evaluation.json')
SNAPSHOTS=Path('evaluation/spike_price_shadow/snapshots')
CONFIG=Path('evaluation/spike_price_shadow_config.json')


def assemble(base,pred,config,generated):
    now=aware(generated);origin=base['origin'];d=pd.Timestamp(origin)
    if base['status']!='shadow_only' or str(now.tz_convert(TZ).date())!=origin:raise ValueError('Missing same-day shadow ensemble')
    times=[aware(base[k]) for k in ('updated','v2_updated','nordic_updated')]
    if max(times)>now or any(str(t.tz_convert(TZ).date())!=origin for t in times):raise ValueError('Stale/future input')
    expected=pd.date_range(d.tz_localize(TZ)+pd.DateOffset(days=1),d.tz_localize(TZ)+pd.DateOffset(days=6),freq='h',inclusive='left').tz_convert('UTC')
    if len(pred)!=len(expected) or pred.target.duplicated().any() or set(pred.target)!=set(expected):raise ValueError('Missing complete predictor grid')
    if not (pred.origin==d).all():raise ValueError('Predictor issue mismatch')
    b=pd.DataFrame(base['hourly']);b['target']=pd.to_datetime(b.start,utc=True)
    if b.target.duplicated().any() or set(b.target)!=set(expected):raise ValueError('Missing complete ensemble grid')
    b=b.merge(pred,on='target',validate='one_to_one');rows=[]
    fixed=correction(b.price,b.risk20,b['tail'],b.weighted,config['rule'])
    if not np.isfinite(b[['price','risk20','risk50']]).all().all() or not ((b.risk50>=0)&(b.risk50<=b.risk20)).all():raise ValueError('Invalid risk score')
    for pos,r in enumerate(b.itertuples()):
        k=r.target;lead=(target_date(k)-d.date()).days
        if int(r.lead)!=lead or aware(r.end)!=k+pd.Timedelta(hours=1):raise ValueError('Target/interval mismatch')
        independent=bool(r.prepublication) and now+pd.Timedelta(minutes=15)<published_cutoff(target_date(k))
        rows.append({'start':k.isoformat(),'end':(k+pd.Timedelta(hours=1)).isoformat(),'lead':lead,
            'base_price':float(r.price),'corrected_price':round(float(fixed[pos]),3),'risk20_score':round(float(r.risk20),6),
            'risk50_score':round(float(r.risk50),6),'prepublication':independent})
    return {'origin':origin,'updated':now.isoformat(),'ensemble_updated':times[0].isoformat(),'v2_updated':times[1].isoformat(),'nordic_updated':times[2].isoformat(),
        'country':'FI','unit':'snt/kWh','vat_included':True,'status':'shadow_only','model':config['version'],'rule':config['rule'],
        'hourly':sorted(rows,key=lambda r:r['start']),'note':'Weather-only price-tail research. Historical gate failed. Scores not calibrated probabilities; 50+ events too rare. No user alerts or production change.'}


def settled(obj,actual,now,config):
    if obj.get('model')!=config['version'] or obj.get('rule')!=config['rule']:return []
    issued=max(aware(obj[k]) for k in ('updated','ensemble_updated','v2_updated','nordic_updated'))+pd.Timedelta(minutes=15)
    rows=[]
    for r in obj['hourly']:
        k=aware(r['start']);d=target_date(k)
        if d>=now.tz_convert(TZ).date() or issued>=published_cutoff(d) or not r['prepublication']:continue
        if (d-pd.Timestamp(obj['origin']).date()).days!=int(r['lead']):raise ValueError('Corrupt snapshot lead')
        a=actual.get(k,np.nan)
        if not np.isfinite([a,r['base_price'],r['corrected_price'],r['risk20_score'],r['risk50_score']]).all():continue
        rows.append({'origin':obj['origin'],'date':str(d),'target':k,'actual':a,'base':r['base_price'],'corrected':r['corrected_price'],'risk20':r['risk20_score'],'risk50':r['risk50_score'],'lead':int(r['lead'])})
    return rows


def summarize(data,config):
    if data.empty:return {'status':'collecting','n':0,'origins':0,'target_days':0}
    b=price_metrics(data,data.base);c=price_metrics(data,data.corrected)
    # Require >=10 distinct spike days and >=30 settled target days, not just
    # many repeated predictions of one physical hour. Keep all price leads.
    high=data.actual*VAT>=20;extreme=data.actual*VAT>=50
    counts=data.groupby('lead').origin.nunique()
    ready=(data.origin.nunique()>=28 and data.date.nunique()>=30 and data.loc[high,'date'].nunique()>=10 and len(counts)==5 and counts.min()>=20)
    by=[]
    for lead,g in data.groupby('lead'):
        by.append({'lead':int(lead),'base':price_metrics(g,g.base),'corrected':price_metrics(g,g.corrected)})
    gate=ready and qualifies(b,c) and all(z['corrected']['mae']<=1.05*z['base']['mae'] for z in by)
    return {'status':'eligible_for_review' if gate else 'keep_shadow' if ready else 'collecting',
        'n':len(data),'origins':int(data.origin.nunique()),'target_days':int(data.date.nunique()),'spike_days':int(data.loc[high,'date'].nunique()),
        'extreme_days':int(data.loc[extreme,'date'].nunique()),'base':b,'corrected':c,'by_lead':by,
        'risk20':event_metrics(high.astype(int),data.risk20,config['risk20_cutoff']),
        'risk50':event_metrics(extreme.astype(int),data.risk50,config['risk50_cutoff'])}


def run(history='history/prices.csv',base_path='docs/forecast-ensemble-shadow.json',output=OUTPUT,evaluation=EVALUATION,folder=SNAPSHOTS,config_path=CONFIG,refresh=True):
    now=pd.Timestamp.now(tz='UTC');base=read(base_path);config=read(config_path)
    if not base or not config:raise ValueError('Missing same-issue ensemble or frozen config')
    short,data,actual,issue,_=prepare(now,history,refresh=refresh)
    if str(issue.date())!=base['origin']:raise ValueError('Stale base forecast')
    pred=predictors(data[data.date<issue],short[short.origin==issue],FEATURES)
    obj=assemble(base,pred,config,pd.Timestamp.now(tz='UTC'))
    save_json(output,obj);snapshot(obj,folder)
    rows=[];generated=aware(obj['updated'])
    for p in sorted(Path(folder).glob('????-??-??.json')):
        s=read(p)
        if (generated.tz_convert(TZ).date()-pd.Timestamp(s['origin']).date()).days<=120:rows.extend(settled(s,actual,generated,config))
    result={'updated':obj['updated'],'status':'shadow_only','snapshots':len(list(Path(folder).glob('????-??-??.json'))),'hourly':summarize(pd.DataFrame(rows),config),'note':'Prospective, no production promotion and no alerts. Weather-only; restricted market outage source not used.'}
    save_json(evaluation,result);print(json.dumps(result),flush=True);return obj

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--no-refresh',action='store_true');a=p.parse_args();run(refresh=not a.no_refresh)
