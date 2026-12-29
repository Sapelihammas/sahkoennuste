"""Private matched Swedish net surplus and Finnish price-spike experiment.
Only original code and synthetic tests can be public until data rights for
the compiled inputs are resolved. No production model or dashboard changes.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from wind_hybrid_model import save
from collect_esett_sweden import ROOT,GROUPS
from swedish_surplus_model import oof,attach_price,SURPLUS_FEATURES,PREDICTIONS,SURPLUS,DELAY,attach_lags
from regional_wind_research import BASE_CACHE
from jao_capacity_research import PREP,ISSUE,prepare,risk
from low_wind_research import BASE_FS,AS_OF
from train_weather_challenger import split
from spike_price_research import predictors,risk_fit,matched,apply_rule,price_metrics,qualifies,label
from scarcity_risk_research import budget_threshold

OUT=ROOT/'swedish_surplus_experiment.json'
OOF=ROOT/'swedish_surplus_oof.pkl'

def paired_day_bootstrap(control,candidate,th_a,th_b,draws=4000):
    # Correlated forecasts of the same delivery hour/day are not independent.
    keys=['origin','target']
    joined=control[['origin','target','date','actual','risk20']].merge(candidate[keys+['risk20']],on=keys,validate='one_to_one',suffixes=('_a','_b'))
    if len(joined)!=len(control) or len(joined)!=len(candidate):raise ValueError('Different paired forecast rows')
    y=label(joined,20)==1;a=joined.risk20_a>=th_a;b=joined.risk20_b>=th_b
    counts=pd.DataFrame({'date':joined.date,'event':y.astype(int),'a':(y&a).astype(int),'b':(y&b).astype(int),'alert_a':a.astype(int),'alert_b':b.astype(int)}).groupby('date').sum().to_numpy()
    rng=np.random.default_rng(42);idx=rng.integers(0,len(counts),(draws,len(counts)));m=counts[idx].sum(axis=1)
    m=m[(m[:,0]>0)&(m[:,3]>0)&(m[:,4]>0)]
    if not len(m):raise ValueError('No valid bootstrap samples')
    delta_recall=(m[:,2]-m[:,1])/m[:,0]
    delta_precision=m[:,2]/m[:,4]-m[:,1]/m[:,3]
    return {'bootstrap':'Delivery-day resamples, 95% percentile interval; exploratory reused test, not a forward accuracy guarantee','recall_delta_pp':list(np.quantile(delta_recall*100,[.025,.5,.975])),'precision_delta_pp':list(np.quantile(delta_precision*100,[.025,.5,.975])),'distinct_days':len(counts)}

def build():
    if not PREP.exists():prepare()
    base=pd.read_pickle(BASE_CACHE)
    actual=pd.read_csv(ROOT/'sweden_hourly.csv',parse_dates=['target']);actual.target=pd.to_datetime(actual.target,utc=True)
    if OOF.exists():
        p=pd.read_pickle(OOF)
        audit=json.loads((ROOT/'mw_refit_audit.json').read_text())
    else:
        p,audit=oof(base,actual);p.to_pickle(OOF);save(ROOT/'mw_refit_audit.json',audit)
    # PREP contains no JAO capacity values, only the previous regional
    # Finnish price control; reused to guarantee identical historical rows.
    d,bv,bt,ev,et,rule,th=pd.read_pickle(PREP)
    z=attach_price(d,p)
    tr,v,tf,t,_,_=split(z,ISSUE)
    if any(x[SURPLUS_FEATURES].isna().any().any() for x in (tr,v,tf,t)):
        raise ValueError('Missing OOF feature on established training/evaluation pairs')
    if [len(tr),len(tf)]!=[81960,89160]:raise ValueError('Frozen historical row coverage changed')
    report={'as_of':AS_OF,'source':'eSett Open Data https://opendata.esett.com/; original calculations, no redistribution of raw data',
        'status':'exploratory_not_promoted','hourly_history':{'n':len(actual),'first':str(actual.target.min()),'last':str(actual.target.max())},
        'mw_refits':audit,'training_rows':[len(tr),len(tf)],'features':SURPLUS_FEATURES,'validation_days':int(bv.date.nunique()),'test_days':int(bt.date.nunique()),
        'note':'21-day lag for settled volumes; archived data may contain later revisions. Predicted surplus = forecast local production minus load, not firm export capability. The physical generation data are settlement aggregates. Risk alert budget from earlier validation only. Previously inspected historical test, no automatic deployment.'}
    # Independent MW quality diagnostic on settled exact-run test targets only.
    settled=t[t.date<ISSUE-pd.Timedelta(days=DELAY)].merge(actual,on='target',validate='many_to_one')
    report['mw_test']={'n':len(settled),'days':int(settled.date.nunique()),'metrics':{}}
    if not len(settled):raise ValueError('No settled MW diagnostic rows')
    for g in GROUPS:
        for k in ('load','wind','nonwind','surplus'):
            obs=settled[f'{g}_{k}_mw'];pred=settled[f'{g}_{k}_forecast_mw']
            report['mw_test']['metrics'][f'{g}_{k}']={'mae_mw':float(np.abs(obs-pred).mean()),'bias_mw':float((pred-obs).mean())}
    actual_sum=settled.se_north_surplus_mw+settled.se_south_surplus_mw
    # Delayed 28-day observed-surplus mean is a simple, as-of comparator.
    actual_series=actual.set_index('target').sort_index()
    raw=actual_series.se_north_surplus_mw+actual_series.se_south_surplus_mw
    lagged=raw.rolling('28D',min_periods=24*21).mean()
    cutoff=(pd.DatetimeIndex(settled.origin)-pd.Timedelta(days=DELAY)).tz_localize('Europe/Helsinki').tz_convert('UTC')-pd.Timedelta(hours=1)
    naive=lagged.reindex(cutoff).to_numpy()
    report['mw_test']['metrics']['se_surplus']={'mae_mw':float(np.abs(actual_sum-settled.se_surplus_forecast_mw).mean()),'bias_mw':float((settled.se_surplus_forecast_mw-actual_sum).mean()),
        'delayed_28day_mean_mae_mw':float(np.nanmean(np.abs(actual_sum.to_numpy()-naive)))}
    av=matched(bv,ev);at=matched(bt,et)
    previous=json.loads(Path('evaluation/low_wind_experiment.json').read_text())['price']['previous_regional']
    for k,x in [('validation',av),('test',at)]:
        m=price_metrics(x,apply_rule(x,rule))
        if not np.isclose(m['mae'],previous[k]['mae'],atol=1e-5,rtol=0):raise ValueError('Frozen control mismatch')
    report['control']={'validation':price_metrics(av,apply_rule(av,rule)),'test':price_metrics(at,apply_rule(at,rule)),'risk_threshold':th,'risk_validation':risk(av,th),'risk_test':risk(at,th)}
    save(OUT,report)
    print('MW diagnostic',report['mw_test'],flush=True)
    print('Fitting matched Swedish surplus challenger',flush=True)
    cv=predictors(tr,v,BASE_FS+SURPLUS_FEATURES);print('Validation fit complete',flush=True)
    ct=predictors(tf,t,BASE_FS+SURPLUS_FEATURES);print('Test fit complete',flush=True)
    av2=matched(bv,cv);at2=matched(bt,ct)
    threshold=budget_threshold(av2.risk20,report['control']['risk_validation']['alerts'])
    report['capacity_independent_surplus']={'validation':price_metrics(av2,apply_rule(av2,rule)),'test':price_metrics(at2,apply_rule(at2,rule)),'risk_threshold':threshold,
        'risk_validation':risk(av2,threshold),'risk_test':risk(at2,threshold)}
    c=report['control'];m=report['capacity_independent_surplus']
    report['price_gate_passed']=all(qualifies(c[k],m[k]) for k in ('validation','test'))
    report['risk_gate_passed']=all(m[k]['average_precision']>=1.02*c[k]['average_precision'] and m[k]['brier']<=c[k]['brier'] for k in ('risk_validation','risk_test'))
    report['by_lead']={}
    for l in range(1,6):
        report['by_lead'][str(l)]={}
        for name,x,thx in [('control',at,th),('surplus',at2,threshold)]:
            q=x[x.lead==l];report['by_lead'][str(l)][name]={'price':price_metrics(q,apply_rule(q,rule)),'risk':risk(q,thx)}
    report['paired_target_day_bootstrap']=paired_day_bootstrap(at,at2,th,threshold)
    save(OUT,report)
    print('Paired price comparison',c['test']['mae'],m['test']['mae'],'spike',c['test']['spike_mae'],m['test']['spike_mae'],'risk',c['risk_test'],m['risk_test'],flush=True)
    # Separate lead-one risk model, independent of price correction.
    # Both fit on same full lead-one history; equal alert budget on earlier
    # matched lead-one validation, defined from frozen previous control.
    budget=int((av.loc[av.lead==1,'risk20']>=th).sum())
    specialist={}
    for name,fs in [('previous_features_lead1',BASE_FS),('swedish_surplus_lead1',BASE_FS+SURPLUS_FEATURES)]:
        outputs=[]
        for a,b,ref in [(tr,v,bv),(tf,t,bt)]:
            a=a[a.lead==1];b=b[b.lead==1]
            score=risk_fit(a,fs,20).predict_proba(b[fs])[:,1]
            q=b[['origin','target','date','actual']].assign(risk20=score).merge(ref[['origin','target']],on=['origin','target'],validate='one_to_one')
            outputs.append(q)
        q,r=outputs;thr=budget_threshold(q.risk20,budget)
        specialist[name]={'threshold':thr,'validation':risk(q,thr),'test':risk(r,thr)}
        print('Lead1',name,specialist[name],flush=True)
    report['lead1_specialist']={'models':specialist,'validation_alert_budget':budget}
    save(OUT,report)
    return report

if __name__=='__main__':build()
