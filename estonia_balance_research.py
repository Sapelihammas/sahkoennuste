"""Private matched Estonia + Sweden price-risk research.
All result values, measured Elering history and predictions stay private.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from collect_elering_balance import ROOT
from collect_estonia_weather import load
from estonia_balance_model import oof,attach_price,MODEL_FEATURES,DELAY
from wind_hybrid_model import save
from regional_wind_research import BASE_CACHE
from jao_capacity_research import PREP,ISSUE,risk
from swedish_surplus_research import ROOT as SE_ROOT,OOF as SE_OOF,SURPLUS_FEATURES,paired_day_bootstrap
from swedish_surplus_model import attach_price as attach_sweden
from low_wind_research import AS_OF,BASE_FS
from train_weather_challenger import split,fit
from spike_price_research import risk_fit,label,matched,apply_rule,price_metrics,qualifies
from scarcity_risk_research import budget_threshold

OUT=ROOT/'estonia_balance_experiment.json'
OOF=ROOT/'estonia_balance_oof.pkl'
CONTROL=ROOT/'sweden_control_predictions.pkl'
SE_FS=BASE_FS+SURPLUS_FEATURES

def heads(tr,e,fs):
    """Previous fixed price correction uses only risk20 and tail head.
    Avoid training unused 50-snt and weighted heads; exact same risk20
    classifier and high-hour absolute-error regression as prior experiment.
    """
    prob=risk_fit(tr,fs,20).predict_proba(e[fs])[:,1]
    high=fit(tr[label(tr,20)==1],fs,'absolute_error').predict(e[fs])
    from forecast_extended import VAT
    high=high*VAT
    return pd.DataFrame({'origin':e.origin,'target':e.target,'risk20':prob,'tail':high,'weighted':high})

def prior_frame():
    d,bv,bt,_,_,rule,_=pd.read_pickle(PREP);sw=pd.read_pickle(SE_OOF)
    z=attach_sweden(d,sw)
    if z[SURPLUS_FEATURES].isna().any().any():raise ValueError('Previous Sweden forecast coverage mismatch')
    if rule['method']!='tail':raise ValueError('Unexpected fixed correction rule')
    return z,bv,bt,rule

def control():
    z,bv,bt,rule=prior_frame();tr,v,tf,t,_,_=split(z,ISSUE)
    print('Reproducing Sweden control',len(tr),len(tf),flush=True)
    av=matched(bv,heads(tr,v,SE_FS));print('Sweden control validation',flush=True)
    at=matched(bt,heads(tf,t,SE_FS));print('Sweden control test',flush=True)
    prev=json.loads((SE_ROOT/'swedish_surplus_experiment.json').read_text())['capacity_independent_surplus']
    th=float(prev['risk_threshold'])
    for k,q in [('validation',av),('test',at)]:
        m=price_metrics(q,apply_rule(q,rule));r=risk(q,th)
        if not np.isclose(m['mae'],prev[k]['mae'],atol=1e-5,rtol=0) or r['true_positive']!=prev['risk_'+k]['true_positive']:raise ValueError('Previous Sweden control not reproduced')
    pd.to_pickle((z,bv,bt,rule,av,at,th),CONTROL)
    print('Sweden control exactly reproduced',flush=True)

def build_oof():
    actual=pd.read_csv(ROOT/'estonia_hourly.csv',parse_dates=['target']);actual.target=pd.to_datetime(actual.target,utc=True)
    base=pd.read_pickle(BASE_CACHE);w=load()
    p,audit=oof(base,w,actual)
    p.to_pickle(OOF);save(ROOT/'mw_refit_audit.json',audit)
    print('Estonia OOF rows',len(p),'finite',int(p.ee_load_forecast_mw.notna().sum()),flush=True)

def compare():
    if not CONTROL.exists():control()
    if not OOF.exists():build_oof()
    z,bv,bt,rule,av,at,th=pd.read_pickle(CONTROL)
    p=pd.read_pickle(OOF);actual=pd.read_csv(ROOT/'estonia_hourly.csv',parse_dates=['target']);actual.target=pd.to_datetime(actual.target,utc=True)
    raw=z.merge(p,on=['origin','target','exact_run'],validate='one_to_one')
    _,v,_,t,_,_=split(raw,ISSUE)
    cols=['ee_component_surplus_forecast_mw','ee_direct_surplus_forecast_mw','ee_surplus_mean28']
    scores={}
    for name,q in [('validation',v),('test',t)]:
        k=q[q.date<ISSUE-pd.Timedelta(days=DELAY)].merge(actual,on='target',validate='many_to_one').dropna(subset=[*cols,'ee_load_forecast_mw','ee_gen_forecast_mw'])
        scores[name]={'n':len(k),'days':int(k.date.nunique()),'mae_mw':{col:float((k[col]-k.ee_surplus_mw).abs().mean()) for col in cols},
            'load_mae_mw':float((k.ee_load_forecast_mw-k.ee_load_mw).abs().mean()),'gen_mae_mw':float((k.ee_gen_forecast_mw-k.ee_gen_mw).abs().mean())}
    selected=min(cols[:2],key=lambda c:scores['validation']['mae_mw'][c])
    print('Estonia MW scores',scores,'selected validation',selected,flush=True)
    x=attach_price(z,p,selected)
    tr,v,tf,t,_,_=split(x,ISSUE)
    if [len(tr),len(tf)]!=[81960,89160]:raise ValueError('Unexpected price train coverage')
    known=x[['origin','target',*MODEL_FEATURES]].copy()
    def coverage(q):
        m=q[MODEL_FEATURES].notna().all(axis=1)
        return {'pairs':len(q),'known_pairs':int(m.sum()),'known_days':int(q.loc[m,'date'].nunique())}
    # Price train/evaluation row set unchanged; fail closed if more than 5%
    # of matched historical validation/test hours lack the new forecast.
    def mark(q):
        q=q.merge(known,on=['origin','target'],validate='one_to_one')
        q['known']=q[MODEL_FEATURES].notna().all(axis=1)
        return q
    a,b=mark(av),mark(at)
    report={'as_of':AS_OF,'source':'Elering AS public power-system measurement history; Open-Meteo GFS archive, non-commercial research',
        'status':'exploratory_not_promoted','hourly_history':{'n':len(actual),'first':str(actual.target.min()),'last':str(actual.target.max())},
        'mw_scores':scores,'mw_selection':selected,'mw_refits':json.loads((ROOT/'mw_refit_audit.json').read_text()),
        'coverage':{k:coverage(q) for k,q in [('training',tr),('training_final',tf),('validation_full',v),('test_full',t),('validation_paired',a),('test_paired',b)]},
        'note':'Sweden-enhanced private control unchanged, Estonia production and load predictions are statistical proxies for potential surplus; no actual future measurements or late revised dispatch schedules used as risk inputs. Historical latest data may include later corrections despite a conservative 21-day delay. Same previously inspected test, no production change.'}
    if not all(q.known.mean()>=.95 for q in (a,b)):
        report['status']='insufficient_matching_estonia_forecasts';save(OUT,report);return
    if not (a.known.all() and b.known.all()):
        print('Some Estonia predictions missing; retain Sweden control for those hours',flush=True)
    report['sweden_control']={'validation':price_metrics(a,apply_rule(a,rule)),'test':price_metrics(b,apply_rule(b,rule)),
         'risk_validation':risk(a,th),'risk_test':risk(b,th),'risk_threshold':th}
    save(OUT,report)
    fs=SE_FS+MODEL_FEATURES
    pv=heads(tr,v,fs);print('Estonia price validation fit',flush=True)
    pt=heads(tf,t,fs);print('Estonia price test fit',flush=True)
    def replace(q,p):
        p=p.set_index(['origin','target']).reindex(pd.MultiIndex.from_frame(q[['origin','target']]))
        c=q.copy();mask=c.known.to_numpy();cols=['risk20','tail','weighted'];c.loc[mask,cols]=p.loc[mask,cols].to_numpy()
        if c[cols].isna().any().any():raise ValueError('Incomplete prediction grid')
        return c
    av2=replace(a,pv);at2=replace(b,pt)
    # Choose the candidate threshold exclusively on earlier validation
    # matched to previous Sweden alert count; same rule for all leads.
    threshold=budget_threshold(av2.risk20,report['sweden_control']['risk_validation']['alerts'])
    report['estonia_sweden']={'validation':price_metrics(av2,apply_rule(av2,rule)),'test':price_metrics(at2,apply_rule(at2,rule)),
        'risk_validation':risk(av2,threshold),'risk_test':risk(at2,threshold),'risk_threshold':threshold}
    c,m=report['sweden_control'],report['estonia_sweden']
    report['price_gate_passed']=all(qualifies(c[k],m[k]) for k in ('validation','test'))
    report['risk_gate_passed']=all(m[k]['average_precision']>=1.02*c[k]['average_precision'] and m[k]['brier']<=c[k]['brier'] for k in ('risk_validation','risk_test'))
    report['paired_bootstrap']=paired_day_bootstrap(b,at2,th,threshold)
    report['by_lead']={}
    for lead in range(1,6):
        report['by_lead'][str(lead)]={}
        for name,q,thr in [('sweden',b,th),('estonia_sweden',at2,threshold)]:
            s=q[q.lead==lead];report['by_lead'][str(lead)][name]={'price':price_metrics(s,apply_rule(s,rule)),'risk':risk(s,thr)}
    save(OUT,report)
    print('Sweden control',c['test']['mae'],c['test']['spike_mae'],c['risk_test'],flush=True)
    print('Estonia',m['test']['mae'],m['test']['spike_mae'],m['risk_test'],'gates',report['price_gate_passed'],report['risk_gate_passed'],flush=True)
    print('Bootstrapped risk difference',report['paired_bootstrap'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--control-only',action='store_true');p.add_argument('--oof-only',action='store_true');a=p.parse_args()
    if a.control_only:control()
    elif a.oof_only:build_oof()
    else:compare()
