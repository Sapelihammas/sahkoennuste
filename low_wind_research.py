"""Frozen historical low-wind and price-spike experiments.
Private outage/region inputs never exported: only aggregate scores.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import VAT,TZ
from evaluate_wind_forecast import hourly_actual
from wind_hybrid_model import short_frame,load_regional,split as wind_split,save,CONFIG,LOW
from low_wind_model import WEIGHTS,LOWER,DOWNSIDE,oof,point_score,select,qualifies,quantile_score,lower_bound,downside
from regional_wind_research import attach_regional,oof_normalized,VARIANTS,BASE_CACHE,LOAD,WIND,NET,CAP
from net_demand_price_research import add_net_shape,SHAPE,assert_same_pairs,verify_reference,day_bootstrap
from train_weather_challenger import split,fit,v2_pairs
from train_nordic_weather_shadow import FEATURES
from ensemble_research import FIXED,weights_prediction
from residual_demand_research import MW_FEATURES
from spike_system_context import merge_outage_types,TOTAL,TYPE_FEATURES
from spike_price_research import predictors,price_metrics,matched,select_rule,apply_rule,qualifies as price_gate,risk_results
from wind_price_diagnostics import summary as matched_wind_score

AS_OF='2026-12-27T08:00:00Z';OUT=Path('evaluation/low_wind_experiment.json');CACHE=Path('experiments/low_wind_oof.pkl')
BASE_FS=FEATURES+TOTAL+TYPE_FEATURES+MW_FEATURES+SHAPE

def wind_study(issue):
    wind=short_frame(load_regional(),hourly_actual('history/wind_power.csv'))
    wind=wind[wind.origin<issue]
    if CACHE.exists():d=pd.read_pickle(CACHE)
    else:d=oof(wind);d.to_pickle(CACHE)
    if d.origin.max()>=issue:raise ValueError('Future wind OOF rows')
    v,t,_,_=wind_split(d,issue)
    v=v.dropna(subset=[*WEIGHTS,LOWER]);t=t.dropna(subset=[*WEIGHTS,LOWER])
    chosen,opts=select(v);bands=json.loads(CONFIG.read_text())['short_signed_error_band']
    result={'as_of':AS_OF,'selected_on_validation':chosen,'selection':'Low wind <=2000 MW. Prior validation only: >=3% low MAE reduction, lower low-wind overestimate, overall MAE/RMSE <=105% control. Otherwise keep original point. Test previously inspected.',
            'wind':{'point':{},'quantile':{},'validation_pairs':len(v),'test_pairs':len(t)}}
    for k in WEIGHTS:
        result['wind']['point'][k]={'validation':opts[k],'test':point_score(t,k),'test_by_lead':{str(l):point_score(t[t.lead==l],k) for l in range(1,6)}}
    for name,q in [('validation',v),('test',t)]:
        raw=q[LOWER].to_numpy();rec=lower_bound(raw,q[chosen])
        residual=np.maximum(0,q.own_mw.to_numpy()+q.lead.map({int(k):a[0] for k,a in bands.items()}).to_numpy())
        result['wind']['quantile'][name]={'raw_q20':quantile_score(q,raw),'ordered_q20':quantile_score(q,rec),'historical_q10_band_reference_different_nominal_level':quantile_score(q,residual),
            'by_lead':{str(l):quantile_score(q[q.lead==l],rec[q.lead==l]) for l in range(1,6)},'crossing_fraction':float((raw>q[chosen]).mean())}
    result['wind']['point_test_gate']=bool(chosen!='own_mw' and qualifies(result['wind']['point']['own_mw']['test'],result['wind']['point'][chosen]['test']))
    print('Wind study selected',chosen,flush=True)
    for k,r in result['wind']['point'].items():print(k,'val',r['validation'],'test',r['test'],flush=True)
    print('Quantile test',result['wind']['quantile']['test'],flush=True)
    save(OUT,result)
    return d,result

def price_study(wind,result,issue):
    base=pd.read_pickle(BASE_CACHE);d,_=attach_regional(base,'regional_wind_cache')
    d=oof_normalized(d,{'regional_power':VARIANTS['regional_power']})
    d=d.merge(wind[['origin','target','exact_run',*WEIGHTS,LOWER]],on=['origin','target','exact_run'],how='left',validate='one_to_one')
    tr,v,tf,t,_,_=split(base,issue)
    bv=v2_pairs(v,fit(tr,FEATURES,'absolute_error').predict(v[FEATURES]));bt=v2_pairs(t,fit(tf,FEATURES,'absolute_error').predict(t[FEATURES]))
    for x in (bv,bt):x['base']=weights_prediction(x,FIXED)*VAT
    prev=json.loads(Path('evaluation/wind_price_experiment.json').read_text())
    reference=json.loads(Path('evaluation/spike_price_experiment.json').read_text())
    verify_reference(reference,price_metrics(bv,bv.base),price_metrics(bt,bt.base),AS_OF)
    chosen=result['selected_on_validation']
    # Use same rows in all trials, including the reference.
    d=d.dropna(subset=[*WEIGHTS,LOWER,'regional_power',LOAD,'original_wind',CAP]).copy()
    d,audit=merge_outage_types(d)
    result['price']={'frozen_ensemble':{'validation':price_metrics(bv,bv.base),'test':price_metrics(bt,bt.base)},'previous_regional':prev['previous_regional'],'previous_own':prev['models']['selected_regional_wind'],'models':{},'matched_training_rows':None,'notice_coverage':audit}
    # Reuse reference aggregate only after checking identical training row counts.
    variants=[('scarce_point',chosen,False),('scarce_point_q20',chosen,True),('previous_regional_q20','regional_power',True)]
    if chosen=='own_mw':variants=variants[1:]
    for label,col,lower in variants:
        z=d.copy();z[WIND]=z[col];z[NET]=z[LOAD]-z[WIND];z=add_net_shape(z)
        if lower:z=downside(z,col,LOAD)
        trm,vm,tfm,tm,_,_=split(z,issue);assert_same_pairs(v,vm);assert_same_pairs(t,tm)
        rows=[len(trm),len(tfm)]
        if rows!=prev['matched_training_rows']:raise ValueError(f'Training row mismatch {rows}')
        result['price']['matched_training_rows']=rows
        fs=BASE_FS+DOWNSIDE if lower else BASE_FS
        ev=predictors(trm,vm,fs);et=predictors(tfm,tm,fs);a=matched(bv,ev);b=matched(bt,et)
        rule,passed,metric,_=select_rule(a);test=price_metrics(b,apply_rule(b,rule))
        fullv=vm[['origin','target','date','actual']].merge(ev,on=['origin','target'],validate='one_to_one')
        fullt=tm[['origin','target','date','actual']].merge(et,on=['origin','target'],validate='one_to_one')
        fixed=prev['previous_regional']['rule']
        result['price']['models'][label]={'point_column':col,'quantile_features':lower,'rule':rule,'validation':metric,'test':test,'validation_gate_vs_ensemble':passed,'risk':risk_results(a,b,fullv,fullt),
            'fixed_previous_rule':{'validation':price_metrics(a,apply_rule(a,fixed)),'test':price_metrics(b,apply_rule(b,fixed))},'gate_vs_previous_regional':all(price_gate(prev['previous_regional'][k],m) for k,m in [('validation',metric),('test',test)])}
        print('Price',label,'val',metric['mae'],'spike',metric['spike_mae'],'test',test['mae'],'spike',test['spike_mae'],flush=True)
        save(OUT,result)
    # Evaluate MW error on exactly the price pairs, conditional outcomes for diagnosis only.
    q=d.merge(bt[['origin','target']],on=['origin','target'],validate='one_to_one')
    q=q.dropna(subset=['wind_actual','regional_power',*WEIGHTS])
    result['matched_wind']={}
    for col in ['regional_power',*WEIGHTS]:
        result['matched_wind'][col]={k:matched_wind_score(x,col) for k,x in [('all',q),('high_price',q[q.actual*VAT>=20]),('low_wind',q[q.wind_actual<=LOW])]}
    # Model selection on earlier price validation, not historical test.
    models=result['price']['models'];prior=prev['previous_regional']['validation']
    eligible=[k for k,m in models.items() if price_gate(prior,m['validation'])]
    selected=min(eligible,key=lambda k:models[k]['validation']['mae']) if eligible else None
    result['price']['selected_on_validation']=selected
    result['price']['historical_gate_passed']=bool(selected and models[selected]['gate_vs_previous_regional'])
    result['note']='Previously inspected historical evaluation, approximate older forecast vintages train only, revised historical measurements possible. Q20 is estimated conditional lower quantile, not guaranteed bound. No private records, per-hour prices or trained private models exported. No automatic production promotion.'
    save(OUT,result)

def run():
    issue=pd.Timestamp(AS_OF).tz_convert(TZ).tz_localize(None).normalize()
    wind,result=wind_study(issue);price_study(wind,result,issue)
if __name__=='__main__':run()
