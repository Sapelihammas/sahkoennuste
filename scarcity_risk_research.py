"""Private matched historical price and public wind scarcity risk experiment.
All local caches and per-hour private research predictions stay private.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import VAT,TZ
from wind_hybrid_model import split as wind_split,save
from low_wind_model import WEIGHTS,LOWER,DOWNSIDE,downside
from scarcity_risk_model import RAW,PROB,REF,REF_Q,RISK_FEATURES,SYSTEM_FEATURES,labels,oof,score,add_risk_features
from low_wind_research import AS_OF,CACHE,BASE_FS
from regional_wind_research import attach_regional,oof_normalized,VARIANTS,BASE_CACHE,LOAD,WIND,NET,CAP
from net_demand_price_research import add_net_shape,assert_same_pairs,verify_reference
from train_weather_challenger import split,fit,v2_pairs
from train_nordic_weather_shadow import FEATURES
from ensemble_research import FIXED,weights_prediction,event_metrics,risk_threshold
from spike_system_context import merge_outage_types
from market_outage_features import GEN,BORDER
from spike_price_research import predictors,price_metrics,matched,select_rule,apply_rule,qualifies,risk_results,label

OUT=Path('evaluation/scarcity_risk_experiment.json')
CACHE_OUT=Path('experiments/scarcity_risk_oof.pkl')

def wind_study(issue):
    wind=pd.read_pickle(CACHE)
    if CACHE_OUT.exists():d=pd.read_pickle(CACHE_OUT)
    else:d=oof(wind,references=True);d.to_pickle(CACHE_OUT)
    v,t,_,_=wind_split(d,issue)
    v=v.dropna(subset=[RAW,PROB,REF,REF_Q]);t=t.dropna(subset=[RAW,PROB,REF,REF_Q])
    result={'as_of':AS_OF,'wind':{'validation_pairs':len(v),'test_pairs':len(t),'models':{}},'note':'Exploratory previously inspected history. Wind probability calibration uses earlier settled exact OOF dates only, falls back to raw score during warmup; no promotion.'}
    for col in (REF,REF_Q,RAW,PROB):
        threshold=risk_threshold(labels(v),v[col].to_numpy())
        result['wind']['models'][col]={'threshold':threshold,'validation':score(v,col,threshold),'test':score(t,col,threshold),'test_by_lead':{str(l):score(t[t.lead==l],col,threshold) for l in range(1,6)}}
        x=result['wind']['models'][col];print('Wind',col,'val',x['validation']['brier'],'test',x['test']['brier'],x['test']['average_precision'],'recall',x['test']['recall'],'precision',x['test']['precision'],flush=True)
    save(OUT,result)
    return d,result

def budget_threshold(p,n):
    # Validation alert budget only. Handle ties conservatively with a threshold
    # just above tied scores if needed; never select a threshold on test.
    a=np.sort(np.asarray(p,float))[::-1]
    if not 0<=n<=len(a):raise ValueError('Invalid alert budget')
    if n==0:return float(np.nextafter(a[0],np.inf))
    if n==len(a):return float(a[-1])
    if a[n-1]==a[n]:return float(np.nextafter(a[n-1],np.inf))
    return float((a[n-1]+a[n])/2)

def risk_at_budget(v,t,n):
    th=budget_threshold(v.risk20,n)
    return {'threshold':th,'validation':event_metrics(label(v,20),v.risk20,th),'test':event_metrics(label(t,20),t.risk20,th)}

def price_study(wind,result,issue):
    base=pd.read_pickle(BASE_CACHE);d,_=attach_regional(base,'regional_wind_cache')
    d=oof_normalized(d,{'regional_power':VARIANTS['regional_power']})
    d=d.merge(wind[['origin','target','exact_run',*WEIGHTS,LOWER,PROB]],on=['origin','target','exact_run'],how='left',validate='one_to_one')
    tr,v,tf,t,_,_=split(base,issue)
    bv=v2_pairs(v,fit(tr,FEATURES,'absolute_error').predict(v[FEATURES]));bt=v2_pairs(t,fit(tf,FEATURES,'absolute_error').predict(t[FEATURES]))
    for x in (bv,bt):x['base']=weights_prediction(x,FIXED)*VAT
    verify_reference(json.loads(Path('evaluation/spike_price_experiment.json').read_text()),price_metrics(bv,bv.base),price_metrics(bt,bt.base),AS_OF)
    prev=json.loads(Path('evaluation/low_wind_experiment.json').read_text())['price']
    d=d.dropna(subset=[*WEIGHTS,LOWER,'regional_power',LOAD,'original_wind',CAP,PROB]);d,audit=merge_outage_types(d)
    d[WIND]=d.regional_power;d[NET]=d[LOAD]-d[WIND];d=add_net_shape(d)
    d=add_risk_features(d,NET,[GEN[0],GEN[2]],BORDER[0]);d=downside(d,'regional_power',LOAD)
    result['price']={'models':{},'matched_training_rows':None,'notice_coverage':audit,
        'note':'Reported import restrictions, not actual final flow-based capacity. Explicit interactions with forecast net load, reported non-wind generation outages and import limits are statistical proxies. Q20 is a wind estimate, not guaranteed lower bound.'}
    variants={'control':BASE_FS,'wind_probability':BASE_FS+RISK_FEATURES,'system_probability_downside':BASE_FS+RISK_FEATURES+SYSTEM_FEATURES+DOWNSIDE}
    budget=None
    for name,fs in variants.items():
        trm,vm,tfm,tm,_,_=split(d,issue);assert_same_pairs(v,vm);assert_same_pairs(t,tm)
        rows=[len(trm),len(tfm)]
        if rows!=prev['matched_training_rows']:raise ValueError(f'Training row mismatch {rows}')
        result['price']['matched_training_rows']=rows
        ev=predictors(trm,vm,fs);et=predictors(tfm,tm,fs);a=matched(bv,ev);b=matched(bt,et)
        rule,passed,metric,_=select_rule(a);test=price_metrics(b,apply_rule(b,rule))
        fullv=vm[['origin','target','date','actual']].merge(ev,on=['origin','target'],validate='one_to_one');fullt=tm[['origin','target','date','actual']].merge(et,on=['origin','target'],validate='one_to_one')
        risk=risk_results(a,b,fullv,fullt)
        if name=='control':
            for key,actual in [('validation',metric),('test',test)]:
                if not np.isclose(actual['mae'],prev['previous_regional'][key]['mae'],atol=1e-5,rtol=0):raise ValueError('Previous regional control failed to reproduce')
            budget=risk['20']['validation']['alerts']
        m={'rule':rule,'validation':metric,'test':test,'risk':risk,'fixed_validation_alert_budget':risk_at_budget(a,b,budget),
           'gate_vs_previous_regional':all(qualifies(prev['previous_regional'][k],s) for k,s in [('validation',metric),('test',test)])}
        result['price']['models'][name]=m;print('Price',name,'val/test',metric['mae'],test['mae'],'spike',test['spike_mae'],'risk20',risk['20']['test'],'budget',m['fixed_validation_alert_budget']['test'],flush=True);save(OUT,result)
    models=result['price']['models'];ref=models['control']['risk']['20']['validation']
    # Risk-specific gate: AP >=2% higher and Brier not worse on validation.
    options=[k for k,m in models.items() if k!='control' and m['risk']['20']['validation']['average_precision']>=1.02*ref['average_precision'] and m['risk']['20']['validation']['brier']<=ref['brier']]
    choice=max(options,key=lambda k:models[k]['risk']['20']['validation']['average_precision']) if options else None
    result['price']['risk_validation_selected']=choice
    test_ref=models['control']['risk']['20']['test']
    result['price']['risk_historical_gate_passed']=bool(choice and models[choice]['risk']['20']['test']['average_precision']>=1.02*test_ref['average_precision'] and models[choice]['risk']['20']['test']['brier']<=test_ref['brier'])
    result['price']['point_gate_passed']=any(m['gate_vs_previous_regional'] for k,m in models.items() if k!='control')
    save(OUT,result)

def run():
    issue=pd.Timestamp(AS_OF).tz_convert(TZ).tz_localize(None).normalize()
    wind,result=wind_study(issue);price_study(wind,result,issue)
if __name__=='__main__':run()
