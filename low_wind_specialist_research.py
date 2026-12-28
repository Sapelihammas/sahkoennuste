"""Exploratory supplemental scarce-wind price features, not replacement point.
Aggregate results only, using the same previous private price benchmark.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import VAT,TZ
from wind_hybrid_model import split as wind_split,save,expected_hours
from low_wind_model import WEIGHTS,LOWER,point_score,quantile_score,lower_bound
from low_wind_gate import choose,gate,GATED
from low_wind_research import AS_OF,CACHE,OUT,BASE_FS
from regional_wind_research import attach_regional,oof_normalized,VARIANTS,BASE_CACHE,LOAD,WIND,NET,CAP
from net_demand_price_research import add_net_shape,assert_same_pairs,verify_reference
from train_weather_challenger import split,fit,v2_pairs
from train_nordic_weather_shadow import FEATURES
from ensemble_research import FIXED,weights_prediction
from spike_system_context import merge_outage_types
from spike_price_research import predictors,price_metrics,matched,select_rule,apply_rule,qualifies,risk_results

SPECIAL=['wind_scarce_specialist_mw','wind_scarce_specialist_gap_mw','net_load_scarce_specialist_mw','net_scarce_day_peak_mw']

def specialist_features(d,col,point,load):
    z=d.sort_values(['origin','target']).copy()
    if z.duplicated(['origin','target']).any():raise ValueError('Duplicate target hours')
    z[SPECIAL[0]]=z[col];z[SPECIAL[1]]=z[point]-z[col]
    z[SPECIAL[2]]=z[load]-z[col];g=z.groupby(['origin','date'])[SPECIAL[2]]
    complete=(g.transform('count')==expected_hours(z.date))&(g.transform('size')==expected_hours(z.date))
    z[SPECIAL[3]]=g.transform('max').where(complete)
    return z.sort_index()

def run():
    report=json.loads(OUT.read_text());wind=pd.read_pickle(CACHE);issue=pd.Timestamp(AS_OF).tz_convert(TZ).tz_localize(None).normalize()
    v,t,_,_=wind_split(wind,issue);v=v.dropna(subset=[*WEIGHTS,LOWER]);t=t.dropna(subset=[*WEIGHTS,LOWER])
    # Validation-estimated empirical Q20 residual reference, scored only later.
    offsets={int(l):float(np.quantile(g.actual-g.own_mw,.2)) for l,g in v.groupby('lead')}
    empirical=np.maximum(0,t.own_mw.to_numpy()+t.lead.map(offsets).to_numpy())
    report['wind']['quantile']['test']['empirical_own_q20_reference']=quantile_score(t,empirical)
    report['wind']['quantile']['empirical_q20_offset_mw']={str(k):a for k,a in offsets.items()}
    # Forecast-only gates, no actual MW used for application.
    chosen,gates=choose(v);report['wind']['forecast_gate_experiment']={'selected_on_validation':chosen,'validation_grid':gates,'note':'No gate retained unless low MAE improves >=3%, overall MAE <=102% of own, RMSE <=105%, and low overestimate decreases.'}
    if chosen:report['wind']['forecast_gate_experiment']['test']=point_score(t.assign(**{GATED:gate(t,chosen)}),GATED)
    # Choose the specialist solely for scarce-wind accuracy on earlier validation,
    # regardless of aggregate MAE: it is not the central wind point.
    specialist=min(WEIGHTS,key=lambda k:point_score(v,k)['low_mae'])
    report['wind']['specialist_selected_on_validation']=specialist
    save(OUT,report)
    base=pd.read_pickle(BASE_CACHE);d,_=attach_regional(base,'regional_wind_cache')
    d=oof_normalized(d,{'regional_power':VARIANTS['regional_power']})
    d=d.merge(wind[['origin','target','exact_run',*WEIGHTS,LOWER]],on=['origin','target','exact_run'],how='left',validate='one_to_one')
    tr,v,tf,t,_,_=split(base,issue)
    bv=v2_pairs(v,fit(tr,FEATURES,'absolute_error').predict(v[FEATURES]));bt=v2_pairs(t,fit(tf,FEATURES,'absolute_error').predict(t[FEATURES]))
    for x in (bv,bt):x['base']=weights_prediction(x,FIXED)*VAT
    verify_reference(json.loads(Path('evaluation/spike_price_experiment.json').read_text()),price_metrics(bv,bv.base),price_metrics(bt,bt.base),AS_OF)
    d=d.dropna(subset=[*WEIGHTS,LOWER,'regional_power',LOAD,'original_wind',CAP])
    d,audit=merge_outage_types(d);d[WIND]=d.regional_power;d[NET]=d[LOAD]-d[WIND];d=add_net_shape(d)
    d=specialist_features(d,specialist,'regional_power',LOAD)
    trm,vm,tfm,tm,_,_=split(d,issue);assert_same_pairs(v,vm);assert_same_pairs(t,tm)
    if [len(trm),len(tfm)]!=report['price']['matched_training_rows']:raise ValueError('Training row mismatch')
    fs=BASE_FS+SPECIAL
    ev=predictors(trm,vm,fs);et=predictors(tfm,tm,fs);a=matched(bv,ev);b=matched(bt,et)
    rule,passed,metric,_=select_rule(a);test=price_metrics(b,apply_rule(b,rule))
    fullv=vm[['origin','target','date','actual']].merge(ev,on=['origin','target'],validate='one_to_one')
    fullt=tm[['origin','target','date','actual']].merge(et,on=['origin','target'],validate='one_to_one')
    prev=report['price']['previous_regional'];fixed=prev['rule']
    result={'point_column':'regional_power','supplemental_specialist_column':specialist,'rule':rule,'validation':metric,'test':test,'validation_gate_vs_ensemble':passed,
        'risk':risk_results(a,b,fullv,fullt),'fixed_previous_rule':{'validation':price_metrics(a,apply_rule(a,fixed)),'test':price_metrics(b,apply_rule(b,fixed))},
        'gate_vs_previous_regional':all(qualifies(prev[k],m) for k,m in [('validation',metric),('test',test)])}
    report['price']['models']['previous_regional_specialist']=result
    candidates=report['price']['models'];elig=[k for k,m in candidates.items() if qualifies(prev['validation'],m['validation'])]
    selected=min(elig,key=lambda k:candidates[k]['validation']['mae']) if elig else None
    report['price']['selected_on_validation']=selected;report['price']['historical_gate_passed']=bool(selected and candidates[selected]['gate_vs_previous_regional'])
    report['supplemental_note']='Additional exploratory hypothesis after prior test inspection. Selection of specialist uses earlier wind validation only; no test-based threshold selection. Previously inspected test; no production promotion.'
    save(OUT,report);print('Specialist',specialist,metric,test,result['risk']['20']['test'],flush=True)
if __name__=='__main__':run()
