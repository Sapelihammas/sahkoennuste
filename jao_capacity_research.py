"""Private exploratory matched price-risk benchmark, JAO preliminary net position.
Historical lastModifiedOn is only a conservative proxy, not a vintage archive.
No raw capacities, predictions, fitted models, or results are published.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from forecast_extended import VAT,TZ
from wind_hybrid_model import save
from low_wind_model import WEIGHTS,LOWER
from scarcity_risk_model import PROB
from low_wind_research import AS_OF,BASE_FS
from regional_wind_research import attach_regional,oof_normalized,VARIANTS,BASE_CACHE,LOAD,WIND,NET,CAP
from net_demand_price_research import add_net_shape,assert_same_pairs,verify_reference
from train_weather_challenger import split,fit,v2_pairs
from train_nordic_weather_shadow import FEATURES
from ensemble_research import FIXED,weights_prediction,event_metrics,risk_threshold
from spike_system_context import merge_outage_types
from spike_price_research import predictors,price_metrics,matched,apply_rule,qualifies,label
from scarcity_risk_research import budget_threshold
from collect_jao_preliminary import PRIVATE,ROWS,AUDIT,hour_features

OUT=PRIVATE/'jao_capacity_experiment.json'
PREP=PRIVATE/'price_base.pkl'
FB=['fb_import_max_mw','fb_import_min_quarter_mw','fb_export_max_mw','fb_net_after_import_proxy_mw']
ISSUE=pd.Timestamp(AS_OF).tz_convert(TZ).tz_localize(None).normalize()

def attach_capacity(d,h):
    z=d.merge(h[['origin','target','date','lead',*FB[:3]]],on=['origin','target','date','lead'],how='left',validate='many_to_one')
    z[FB[3]]=z[NET]-z[FB[0]]
    if z.loc[z.lead!=1,FB].notna().any().any():raise ValueError('Capacity outside lead 1')
    return z

def prepare():
    base=pd.read_pickle(BASE_CACHE);d,_=attach_regional(base,'regional_wind_cache')
    d=oof_normalized(d,{'regional_power':VARIANTS['regional_power']})
    wind=pd.read_pickle('experiments/scarcity_risk_oof.pkl')
    d=d.merge(wind[['origin','target','exact_run',*WEIGHTS,LOWER,PROB]],on=['origin','target','exact_run'],how='left',validate='one_to_one')
    tr,v,tf,t,_,_=split(base,ISSUE)
    bv=v2_pairs(v,fit(tr,FEATURES,'absolute_error').predict(v[FEATURES]));bt=v2_pairs(t,fit(tf,FEATURES,'absolute_error').predict(t[FEATURES]))
    for x in (bv,bt):x['base']=weights_prediction(x,FIXED)*VAT
    verify_reference(json.loads(Path('evaluation/spike_price_experiment.json').read_text()),price_metrics(bv,bv.base),price_metrics(bt,bt.base),AS_OF)
    d=d.dropna(subset=[*WEIGHTS,LOWER,'regional_power',LOAD,'original_wind',CAP,PROB]);d,_=merge_outage_types(d)
    d[WIND]=d.regional_power;d[NET]=d[LOAD]-d[WIND];d=add_net_shape(d)
    trm,vm,tfm,tm,_,_=split(d,ISSUE);assert_same_pairs(v,vm);assert_same_pairs(t,tm)
    prev=json.loads(Path('evaluation/low_wind_experiment.json').read_text())['price']
    rows=[len(trm),len(tfm)]
    if rows!=prev['matched_training_rows']:raise ValueError('Row count mismatch')
    print('Preparing identical regional control, training rows',rows,flush=True)
    ev=predictors(trm,vm,BASE_FS);print('Validation control fit',flush=True)
    et=predictors(tfm,tm,BASE_FS);print('Test control fit',flush=True)
    av=matched(bv,ev);at=matched(bt,et);rule=prev['previous_regional']['rule']
    for k,x in [('validation',av),('test',at)]:
        m=price_metrics(x,apply_rule(x,rule))
        if not np.isclose(m['mae'],prev['previous_regional'][k]['mae'],atol=1e-5,rtol=0):raise ValueError('Regional control failed to reproduce')
    fullv=vm[['origin','target','actual']].merge(ev,on=['origin','target'],validate='one_to_one')
    threshold=risk_threshold(label(fullv,20),fullv.risk20)
    pd.to_pickle((d,bv,bt,ev,et,rule,threshold),PREP)
    print('Prepared frozen regional control',flush=True)

def coverage(d):
    return {'pairs':len(d),'days':int(d.date.nunique()),'known_pairs':int(d[FB[0]].notna().sum()),
            'known_days':int(d.loc[d[FB[0]].notna(),'date'].nunique())}

def risk(x,threshold):
    y=label(x,20)
    return {**event_metrics(y,x.risk20,threshold),'event_days':int(x.loc[y==1,'date'].nunique()),'event_hours':int(x.loc[y==1,'target'].nunique())}

def evaluate(quarters):
    d,bv,bt,ev,et,rule,th=pd.read_pickle(PREP)
    h,audit=hour_features(quarters);z=attach_capacity(d,h)
    tr,v,tf,t,_,_=split(z,ISSUE)
    print('As-of proxy coverage',audit,'training',coverage(tr),coverage(tf),flush=True)
    report={'as_of':AS_OF,'status':'exploratory_not_promoted','time_proxy_audit':audit,
        'schema_check':json.loads((PRIVATE/'schema_validation.json').read_text()),
        'coverage':{k:coverage(x) for k,x in [('training',tr),('validation_full',v),('training_final',tf),('test_full',t)]},
        'features':FB,'fixed_correction_rule':rule,
        'limitations':['Only lead 1. D-2 preliminary domain subject to revision, no vintage archive: latest per-row modification timestamp is a proxy for availability, not proof.',
            'Net load minus maximum theoretical import is a model feature, not actual imports or reserve margin.',
            'Previously inspected test window; independent future test required. Private raw records and price outputs not published.']}
    def attach(x,p):
        return matched(x,p).merge(z[['origin','target',FB[0]]].drop_duplicates(['origin','target']),on=['origin','target'],validate='one_to_one')
    av=attach(bv,ev);at=attach(bt,et)
    kv=av[av[FB[0]].notna()];kt=at[at[FB[0]].notna()]
    report['matched_coverage']={'validation':coverage(av),'test':coverage(at),'eligible_validation_event_days':int(kv.loc[label(kv,20)==1,'date'].nunique()),'eligible_test_event_days':int(kt.loc[label(kt,20)==1,'date'].nunique())}
    print('Matched coverage',report['matched_coverage'],flush=True)
    if len(kv)<250 or len(kt)<250 or kv.date.nunique()<15 or kt.date.nunique()<15 or report['coverage']['training']['known_days']<60 or not label(kv,20).any() or not label(kt,20).any():
        report['status']='insufficient_eligible_history';save(OUT,report);return
    report['control']={'validation':price_metrics(kv,apply_rule(kv,rule)),'test':price_metrics(kt,apply_rule(kt,rule)),
        'full_validation':price_metrics(av,apply_rule(av,rule)),'full_test':price_metrics(at,apply_rule(at,rule)),'risk_threshold':th,
        'risk_validation':risk(kv,th),'risk_test':risk(kt,th)}
    save(OUT,report)
    print('Fitting capacity challenger',flush=True)
    cv=predictors(tr,v,BASE_FS+FB);print('Capacity validation fit',flush=True)
    ct=predictors(tf,t,BASE_FS+FB);print('Capacity test fit',flush=True)
    def gate(control,new):
        c=control.copy();n=new.set_index(['origin','target']).reindex(pd.MultiIndex.from_frame(c[['origin','target']]))
        cols=['risk20','risk50','tail','weighted'];idx=c[FB[0]].notna()
        c.loc[idx,cols]=n.loc[idx.to_numpy(),cols].to_numpy()
        if c[cols].isna().any().any():raise ValueError('Incomplete challenger')
        return c
    av2=gate(av,cv);at2=gate(at,ct);vv=av2[av2[FB[0]].notna()];tt=at2[at2[FB[0]].notna()]
    threshold=budget_threshold(vv.risk20,report['control']['risk_validation']['alerts'])
    report['capacity']={'validation':price_metrics(vv,apply_rule(vv,rule)),'test':price_metrics(tt,apply_rule(tt,rule)),
        'full_validation':price_metrics(av2,apply_rule(av2,rule)),'full_test':price_metrics(at2,apply_rule(at2,rule)),
        'risk_threshold':threshold,'risk_validation':risk(vv,threshold),'risk_test':risk(tt,threshold)}
    c=report['control'];m=report['capacity']
    adequate=all(x.date.nunique()>=30 and x.loc[label(x,20)==1,'date'].nunique()>=10 for x in (kv,kt))
    report['review_sample_adequate']=bool(adequate)
    report['price_gate_passed']=bool(adequate and all(qualifies(c[k],m[k]) for k in ('validation','test')))
    report['risk_gate_passed']=bool(adequate and all(m[k]['average_precision']>=1.02*c[k]['average_precision'] and m[k]['brier']<=c[k]['brier'] for k in ('risk_validation','risk_test')))
    report['note']='Matched eligible lead-1 pairs; other leads/unknown hours unchanged. Same training rows, fixed prior correction rule, risk alert budget selected on validation only. Gates are research diagnostic, never automatic promotion.'
    save(OUT,report)
    print('Control',c['test']['mae'],c['test']['spike_mae'],c['risk_test'],flush=True)
    print('Capacity',m['test']['mae'],m['test']['spike_mae'],m['risk_test'],'gates',report['price_gate_passed'],report['risk_gate_passed'],flush=True)

def specialist_risk(quarters):
    """Secondary offline risk-only diagnostic on capacity-eligible lead 1."""
    from spike_price_research import risk_fit
    d,bv,bt,ev,et,rule,th=pd.read_pickle(PREP)
    h,_=hour_features(quarters)
    tr,v,tf,t,_,_=split(attach_capacity(d,h),ISSUE)
    tr,v,tf,t=[q[q[FB[0]].notna()].copy() for q in (tr,v,tf,t)]
    out={}
    # Use the earlier pooled-control validation alert budget for both specialist models.
    n=json.loads(OUT.read_text())['control']['risk_validation']['alerts']
    for name,fs in [('lead1_control',BASE_FS),('lead1_capacity',BASE_FS+FB)]:
      scores=[]
      for a,b,ref in [(tr,v,bv),(tf,t,bt)]:
        p=risk_fit(a,fs,20).predict_proba(b[fs])[:,1]
        q=b[['origin','target','date','actual']].assign(risk20=p)
        q=q.merge(ref[['origin','target']],on=['origin','target'],validate='one_to_one')
        scores.append(q)
      q,r=scores
      threshold=budget_threshold(q.risk20,n)
      out[name]={'threshold':threshold,'training_rows':[len(tr),len(tf)],'validation':risk(q,threshold),'test':risk(r,threshold)}
      print(name,out[name],flush=True)
    x=json.loads(OUT.read_text());x['lead1_specialist_diagnostic']={'models':out,'note':'Secondary exploratory diagnostic after pooled-model result; both models trained on identical capacity-available lead-1 rows only, same earlier pooled-control validation alert budget. No selection on test, no production candidate.'}
    save(OUT,x)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--specialist-risk',action='store_true');p.add_argument('--quarters',default=str(PRIVATE/ROWS));a=p.parse_args()
    if not PREP.exists() or a.prepare_only:prepare()
    if not a.prepare_only:
        q=pd.read_csv(a.quarters)
        if a.specialist_risk:specialist_risk(q)
        else:evaluate(q)
