"""Matched directional constraints + Swedish/Estonian balance experiment.
Private research only; no new API calls, no public data or model outputs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from corridor_capacity_features import build_grid,attach,FEATURES,DIRECTIONAL
from estonia_balance_research import CONTROL,OOF,OUT as PREVIOUS,SE_FS,heads
from estonia_balance_model import attach_price,MODEL_FEATURES
from jao_capacity_research import ISSUE,risk
from low_wind_research import AS_OF
from train_weather_challenger import split
from spike_price_research import matched,apply_rule,price_metrics,qualifies
from scarcity_risk_research import budget_threshold
from swedish_surplus_research import paired_day_bootstrap
from wind_hybrid_model import save

ROOT=Path('experiments/market_private')
OUT=ROOT/'corridor_capacity_experiment.json'
GRID=ROOT/'corridor_notice_grid.pkl'
BASE=SE_FS+MODEL_FEATURES

def scores(a,b,rule,threshold):
    return {'validation':price_metrics(a,apply_rule(a,rule)),'test':price_metrics(b,apply_rule(b,rule)),
            'risk_validation':risk(a,threshold),'risk_test':risk(b,threshold),'risk_threshold':float(threshold)}

def run():
    z,bv,bt,rule,av,at,_=pd.read_pickle(CONTROL)
    previous=json.loads(PREVIOUS.read_text());selected=previous['mw_selection']
    x=attach_price(z,pd.read_pickle(OOF),selected)
    grid,audit=build_grid(ROOT/'umm_fi_revisions.jsonl',x.origin.unique());grid.to_pickle(GRID)
    x=attach(x,grid)
    tr,v,tf,t,_,_=split(x,ISSUE)
    if [len(tr),len(tf)]!=[81960,89160]:raise ValueError('Training row count mismatch')
    if not np.isfinite(x[FEATURES]).all().all():raise ValueError('Incomplete predictor matrix')
    report={'as_of':AS_OF,'status':'exploratory_not_promoted','notice_audit':audit,
            'matched_train_rows':[len(tr),len(tf)],'features':FEATURES,'variants':{},'coverage':{},
            'note':'Same frozen price correction and identical reused matched pairs. Three direction-specific reported constraints only, not verified market capacity; archived missing notices treated as zero reports. No outcomes used in the scenario features.'}
    for name,q in [('train',tr),('validation',v),('test',t)]:
        report['coverage'][name]={'rows':len(q),'days':int(q.date.nunique()),'restriction_pairs':{k:int((q[k]>0).sum()) for k in DIRECTIONAL}}
    print('Corridor coverage',report['coverage'],flush=True)
    pred={};threshold=previous['estonia_sweden']['risk_threshold'];budget=previous['estonia_sweden']['risk_validation']['alerts']
    for name,fs in [('regional_control',BASE),('directional_constraints',BASE+FEATURES)]:
        a=matched(bv,heads(tr,v,fs));print(name,'validation fit',flush=True)
        b=matched(bt,heads(tf,t,fs));print(name,'test fit',flush=True)
        th=threshold if name=='regional_control' else budget_threshold(a.risk20,budget)
        m=scores(a,b,rule,th);report['variants'][name]=m;pred[name]=(a,b,th)
        if name=='regional_control':
            for k in ('validation','test'):
                if not np.isclose(m[k]['mae'],previous['estonia_sweden'][k]['mae'],rtol=0,atol=1e-5):raise ValueError('Previous Estonia control not reproduced')
        else:
            c=report['variants']['regional_control']
            m['price_gate_passed']=all(qualifies(c[k],m[k]) for k in ('validation','test'))
            m['risk_gate_passed']=all(m[k]['average_precision']>=1.02*c[k]['average_precision'] and m[k]['brier']<=c[k]['brier'] for k in ('risk_validation','risk_test'))
            m['day_bootstrap']=paired_day_bootstrap(pred['regional_control'][1],b,threshold,th)
            # Subset is defined by forecast-time restrictions, not actual price.
            q=x[['origin','target',*DIRECTIONAL]];m['restricted_hours']={}
            for label,(_,s,st) in pred.items():
                j=s.merge(q,on=['origin','target'],validate='one_to_one');j=j[j[DIRECTIONAL].gt(0).any(axis=1)]
                m['restricted_hours'][label]={'price':price_metrics(j,apply_rule(j,rule)),'risk':risk(j,st)}
        save(OUT,report)
        print(name,'MAE/spike',m['test']['mae'],m['test']['spike_mae'],'risks',m['risk_test'],flush=True)
    print('Gates',m['price_gate_passed'],m['risk_gate_passed'],'bootstrap',m['day_bootstrap'],flush=True)

if __name__=='__main__':run()
