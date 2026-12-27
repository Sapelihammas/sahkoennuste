"""Private matched price-tail study with out-of-fold MW demand/wind forecasts.
Run on the frozen historical comparison window; no dashboard, model, notices
or individual predictions are exported. All correction choices use earlier validation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import VAT, TZ
from ensemble_research import prepare, weights_prediction, FIXED
from train_weather_challenger import split, fit, v2_pairs, save_json
from train_nordic_weather_shadow import FEATURES
from spike_system_context import merge_outage_types, TOTAL, TYPE_FEATURES
from residual_demand_research import hourly_mw, attach_measurements, oof_mw, MW_FEATURES
from spike_price_research import (predictors, price_metrics, qualifies, matched, select_rule,
                                  apply_rule, risk_results)

NET = MW_FEATURES[2]
SHAPE = ['net_day_mean_mw', 'net_day_peak_mw', 'net_day_range_mw',
         'net_above_day_mean_mw', 'net_hour_ramp_mw']
MODELS = {
    'classified_matched_control': FEATURES + TOTAL + TYPE_FEATURES,
    'weather_net_demand': FEATURES + MW_FEATURES,
    'classified_net_demand': FEATURES + TOTAL + TYPE_FEATURES + MW_FEATURES,
    'classified_net_demand_shape': FEATURES + TOTAL + TYPE_FEATURES + MW_FEATURES + SHAPE,
}


def add_net_shape(df):
    """Use forecasts only, grouped by the original issue and local target day.
    No cross-origin differences. No pretending that a gap is an hourly ramp.
    Day features require complete DST-aware target-day forecasts.
    """
    if df.duplicated(['origin','target']).any():
        raise ValueError('Duplicate forecast hour')
    d=df.sort_values(['origin','target']).copy()
    g=d.groupby(['origin','date'])[NET]
    local=d.date.dt.tz_localize(TZ)
    expected=(local+pd.DateOffset(days=1)-local).dt.total_seconds()/3600
    complete=(g.transform('count')==expected)&(g.transform('size')==expected)
    d[SHAPE[0]]=g.transform('mean').where(complete)
    d[SHAPE[1]]=g.transform('max').where(complete)
    d[SHAPE[2]]=(g.transform('max')-g.transform('min')).where(complete)
    d[SHAPE[3]]=d[NET]-d[SHAPE[0]]
    by_origin=d.groupby('origin')
    d[SHAPE[4]]=by_origin[NET].diff().where(by_origin.target.diff()==pd.Timedelta(hours=1))
    return d.sort_index()


def assert_same_pairs(b, d):
    # Identical comparison dates and leads, not an easier subset after MW warm-up.
    k=['origin','target','lead']
    joined=b[k].merge(d[k],on=k,validate='one_to_one')
    if len(joined)!=len(b) or len(b)!=len(d):
        raise ValueError('MW and frozen reference evaluation pairs differ')


def verify_reference(reference, basev, baset, as_of):
    if reference['as_of']!=as_of:
        raise ValueError('Historical reference issue differs')
    for key,current in [('validation',basev),('test',baset)]:
        original=reference['baseline'][key]
        if current['n']!=original['n'] or not np.isclose(current['mae'],original['mae'],atol=.00001,rtol=0):
            raise ValueError('Baseline did not reproduce frozen reference')


def day_bootstrap(d, candidate, compare, seed=42, draws=3000):
    """Paired calendar-day resampling, keeping repeated lead forecasts together.
    Descriptive sensitivity only: adjacent days can still be correlated; this
    previously inspected test cannot establish out-of-sample significance.
    """
    y=d.actual.to_numpy()*VAT
    error=np.abs(np.asarray(candidate)-y)-np.abs(np.asarray(compare)-y)
    q=pd.DataFrame({'date':d.date.to_numpy(),'difference':error}).groupby('date').difference.agg(['sum','size'])
    rng=np.random.default_rng(seed);pick=rng.integers(0,len(q),size=(draws,len(q)))
    changes=q['sum'].to_numpy()[pick].sum(axis=1)/q['size'].to_numpy()[pick].sum(axis=1)
    return {'days':len(q),'mean_delta':float(error.mean()),'p025':float(np.quantile(changes,.025)),
            'p975':float(np.quantile(changes,.975)), 'fraction_improved':float((changes<0).mean())}


def run(as_of,output):
    _,d,_,issue,_=prepare(pd.Timestamp(as_of),refresh=False)
    d,notice_audit=merge_outage_types(d)
    tr,val,tf,te,vstart,tstart=split(d,issue)
    bv=v2_pairs(val,fit(tr,FEATURES,'absolute_error').predict(val[FEATURES]))
    bt=v2_pairs(te,fit(tf,FEATURES,'absolute_error').predict(te[FEATURES]))
    for x in (bv,bt):x['base']=weights_prediction(x,FIXED)*VAT
    basev=price_metrics(bv,bv.base);baset=price_metrics(bt,bt.base)
    reference=json.loads(Path('evaluation/spike_price_experiment.json').read_text())
    verify_reference(reference,basev,baset,as_of)
    old=reference['models']['classified_outages']
    print('Frozen reference',baset['mae'],'old corrected',old['test']['mae'],'pairs',len(bt),flush=True)
    # Reproduce old rule on the same pair row order for direct comparison.
    oldv=matched(bv,predictors(tr,val,FEATURES+TOTAL+TYPE_FEATURES))
    oldt=matched(bt,predictors(tf,te,FEATURES+TOTAL+TYPE_FEATURES))
    oldvp=apply_rule(oldv,old['selected_rule']);oldtp=apply_rule(oldt,old['selected_rule'])
    oldvm=price_metrics(oldv,oldvp);oldtm=price_metrics(oldt,oldtp)
    if not all(np.isclose(a['mae'],b['mae'],atol=.00001,rtol=0) for a,b in [(oldvm,old['validation']),(oldtm,old['test'])]):
        raise ValueError('Old corrected reference did not reproduce')
    print('Reproduced prior correction',oldtm['mae'],flush=True)
    load,wind=[hourly_mw('history/'+p+'.csv') for p in ('consumption','wind_power')]
    d=add_net_shape(oof_mw(attach_measurements(d,load,wind))).dropna(subset=MW_FEATURES)
    mtr,mval,mtf,mte,_,_=split(d,issue)
    assert_same_pairs(val,mval);assert_same_pairs(te,mte)
    report={'as_of':as_of,'status':'private_research_no_production_change','validation_start':str(vstart.date()),'test_start':str(tstart.date()),
        'training_rows':{'original_validation':len(tr),'matched_validation':len(mtr),'original_test':len(tf),'matched_test':len(mtf)},
        'baseline':{'validation':basev,'test':baset},'previous_classified':{'validation':oldvm,'test':oldtm,'rule':old['selected_rule']},
        'mw_forecast_mae':{},'models':{},'notice_coverage':notice_audit,
        'note':'Matched same exact weather evaluation rows. Quarterly earlier-only MW refits; historical realized MW only as training labels or lagged wind proxy. Historical data revisions can affect results. Residual demand = consumption minus wind, not full system balance. Shape uses only same-origin forecast hours; no future realized consumption/weather. Reference test already inspected. No UMM-dependent model, raw records or individual outputs distributed.'}
    for actual,pred in [('load_actual',MW_FEATURES[0]),('wind_actual',MW_FEATURES[1])]:
        x=mte.dropna(subset=[actual,pred]);report['mw_forecast_mae'][pred]={'n':len(x),'mae_mw':float(np.abs(x[actual]-x[pred]).mean())}
    x=mte.dropna(subset=['load_actual','wind_actual']+MW_FEATURES)
    report['mw_forecast_mae'][NET]={'n':len(x),'mae_mw':float(np.abs(x.load_actual-x.wind_actual-x[NET]).mean())}
    for name,f in MODELS.items():
        ev=predictors(mtr,mval,f);et=predictors(mtf,mte,f)
        v=matched(bv,ev);t=matched(bt,et)
        rule,passed,vm,_=select_rule(v);tp=apply_rule(t,rule);tm=price_metrics(t,tp)
        fullv=mval[['origin','target','date','actual']].merge(ev,on=['origin','target'],validate='one_to_one')
        fullt=mte[['origin','target','date','actual']].merge(et,on=['origin','target'],validate='one_to_one')
        # Prior correction reproduced in exact paired order, checked explicitly.
        if not t[['origin','target']].reset_index(drop=True).equals(oldt[['origin','target']].reset_index(drop=True)):
            raise ValueError('Paired predictions not aligned')
        row={'selected_rule':rule,'validation':vm,'test':tm,'validation_gate_vs_ensemble':passed,
            'validation_gate_vs_previous':qualifies(oldvm,vm),'test_gate_vs_previous':qualifies(oldtm,tm),
            'test_gate_vs_ensemble':qualifies(baset,tm),'day_bootstrap_delta_vs_previous':day_bootstrap(t,tp,oldtp),
            'risk':risk_results(v,t,fullv,fullt),'by_lead':[]}
        for lead in sorted(t.lead.unique()):
            mask=t.lead==lead;row['by_lead'].append({'lead':int(lead),'previous':price_metrics(t[mask],oldtp[mask]),'candidate':price_metrics(t[mask],tp[mask])})
        report['models'][name]=row
        print(name,'validation',vm['mae'],'test',tm['mae'],'spike',tm['spike_mae'],'normal',tm['normal_mae'],'gate vs prior',row['validation_gate_vs_previous'],row['test_gate_vs_previous'],flush=True)
    # Isolate net-demand benefit against equal training history, and require
    # improvement over deployed research reference; no post-test choosing.
    control=report['models']['classified_matched_control']
    for name,row in report['models'].items():
        row['validation_gate_vs_matched_control']=qualifies(control['validation'],row['validation'])
        row['test_gate_vs_matched_control']=qualifies(control['test'],row['test'])
    candidates=[k for k,m in report['models'].items() if k!='classified_matched_control' and m['validation_gate_vs_previous'] and m['validation_gate_vs_matched_control']]
    selected=min(candidates,key=lambda k:report['models'][k]['validation']['mae']) if candidates else None
    report['selected_on_validation']=selected
    report['historical_gate_passed']=bool(selected and report['models'][selected]['test_gate_vs_previous'] and report['models'][selected]['test_gate_vs_matched_control'])
    save_json(Path(output),report);print('Saved',output,'selected',selected,flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--as-of',required=True);p.add_argument('--output',default='evaluation/net_demand_price_experiment.json');a=p.parse_args();run(a.as_of,a.output)
