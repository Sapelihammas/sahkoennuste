"""Private as-of outage-aware spike experiment; no raw data/model publication.
Uses existing licensed research caches; only aggregate metrics are exported.
No change to live risk forecasts or production price model.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from ensemble_research import prepare, labels, event_metrics, risk_threshold, SPIKE
from forecast_extended import VAT
from train_weather_challenger import split, model_weights, save_json, v2_pairs
from train_nordic_weather_shadow import FEATURES
from market_outage_features import load_revisions, features_by_origin, GEN, BORDER
from nordic_market_features import nuclear_context, NUCLEAR

PRIVATE=Path('experiments/market_private')
OUT=Path('evaluation/spike_outage_experiment.json')
VARIANTS={'weather':FEATURES, 'domestic_generation':FEATURES+GEN,
          'generation_and_border':FEATURES+GEN+BORDER,
          'regional_availability':FEATURES+GEN+BORDER+NUCLEAR}


def add_outages(data):
    origins=data.origin.unique()
    r,audit=load_revisions(PRIVATE/'umm_fi_revisions.jsonl')
    domestic=features_by_origin(r,origins)
    se,se_audit=nuclear_context(origins)
    features=GEN+BORDER+NUCLEAR
    out=data.merge(domestic[['origin','target']+GEN+BORDER],on=['origin','target'],how='left',validate='one_to_one')
    out=out.merge(se[['origin','target']+NUCLEAR],on=['origin','target'],how='left',validate='one_to_one')
    if len(out)!=len(data) or not np.isfinite(out[features]).all().all() or (out[features]<0).any().any():
        raise ValueError('Missing or invalid as-of restriction features')
    return out,{'finland':audit,'sweden_nuclear':se_audit}


def fit_risk(df,features):
    # Exact same architecture as the existing weather risk model.
    model=HistGradientBoostingClassifier(max_iter=120,learning_rate=.055,max_leaf_nodes=16,
        min_samples_leaf=65,l2_regularization=5,random_state=42,early_stopping=False)
    y=labels(df)
    if min(y.sum(),len(y)-y.sum())<100:raise ValueError('Insufficient event/non-event training samples')
    model.fit(df[features],y,sample_weight=model_weights(df))
    return model


def f1(m):
    p,r=m['precision'],m['recall']
    return 2*p*r/(p+r) if p and r else 0.


def qualifies(base,candidate):
    # Brier checks probability error; AP checks ranking. F1 includes both
    # missed events and false alarms; do not select a model by recall alone.
    return (candidate['brier']<=base['brier'] and
            candidate['average_precision']>=base['average_precision']*1.03 and
            f1(candidate)>=f1(base) and candidate['precision']>=base['precision']-.03)


def paired_metrics(test,pred,threshold):
    pair=v2_pairs(test,np.zeros(len(test)))
    pair=pair.merge(test[['origin','target']].assign(risk=pred),on=['origin','target'],validate='one_to_one')
    return {'distinct_target_days':int(pair.date.nunique()),
        'model':event_metrics(labels(pair),pair.risk,threshold),
        'v2_point_threshold':event_metrics(labels(pair),(pair.v2*VAT>=SPIKE).astype(float),.5)}


def run(as_of,output=OUT):
    now=pd.Timestamp(as_of).tz_convert('UTC')
    _,data,_,issue,weather_audit=prepare(now,refresh=False)
    data,audit=add_outages(data)
    tr,val,tf,te,first_val,first_test=split(data,issue)
    print('Matched forecast-hours:',len(tr),len(val),len(te),flush=True)
    yv,yt=labels(val),labels(te)
    metrics={};probs={}
    for name,features in VARIANTS.items():
        pv=fit_risk(tr,features).predict_proba(val[features])[:,1]
        th=risk_threshold(yv,pv)
        pt=fit_risk(tf,features).predict_proba(te[features])[:,1]
        probs[name]=pt
        m={'threshold':th,'validation':event_metrics(yv,pv,th),'test':event_metrics(yt,pt,th),
           'paired_v2':paired_metrics(te,pt,th),'by_lead':[]}
        for lead,g in te.assign(prob=pt).groupby('lead'):
            m['by_lead'].append({'lead':int(lead),**event_metrics(labels(g),g.prob,th)})
        metrics[name]=m
        print(name,'validation',m['validation'],'test',m['test'],flush=True)
    base=metrics['weather']
    eligible=[k for k,m in metrics.items() if k!='weather' and qualifies(base['validation'],m['validation'])]
    selected=max(eligible,key=lambda k:metrics[k]['validation']['average_precision']) if eligible else 'weather'
    # Same test data already inspected by earlier experiments; gate is only
    # a research signal, not prospective validation or deployment permission.
    passed=selected!='weather' and qualifies(base['test'],metrics[selected]['test'])
    report={'as_of':as_of,'status':'private_research_only_no_production_change','spike_snt_kwh_incl_vat':SPIKE,
        'validation_start':str(first_val.date()),'test_start':str(first_test.date()),
        'test_last_target_date':str(te.date.max().date()),'test_target_days':int(te.date.nunique()),
        'weather_coverage':weather_audit,'notice_coverage':audit,'models':metrics,
        'validation_selected':selected,'historical_gate_passed':passed,
        'package_versions':{'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__},
        'method':'Matched exact GFS 00 UTC vintages, latest available UMM revisions at 08 UTC each issue. Same architecture, thresholds selected on validation only. Counts are forecast-hour pairs, not distinct physical hours.',
        'limitations':'Archived test was previously inspected, not independent. Restrictions are reported unavailable MW, not actual market capacity. Sweden only nuclear. Notices may omit assets/revisions. Scores not calibrated probabilities. No raw notices, features, trained models or forecasts distributed. Public/commercial use rights pending.'}
    save_json(Path(output),report)
    print('Validation selected:',selected,'historical research gate:',passed,flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--as-of',required=True);p.add_argument('--output',default=str(OUT));a=p.parse_args();run(a.as_of,a.output)
