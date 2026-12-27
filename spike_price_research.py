"""Historical point-price tail correction and two separate spike risks.
Weather-only and private outage variants evaluated on identical chronological
pairs; no automatically promoted model, no raw/derived restricted publication.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from forecast_extended import VAT
from ensemble_research import prepare,weights_prediction,FIXED,price_stats,event_metrics,risk_threshold
from train_weather_challenger import split,fit,model_weights,v2_pairs,save_json
from train_nordic_weather_shadow import FEATURES
from spike_system_context import merge_outage_types,TOTAL,TYPE_FEATURES

THRESHOLDS=(20.,50.)
MODELS={'weather':FEATURES,'classified_outages':FEATURES+TOTAL+TYPE_FEATURES}
# Frozen search space. Select only on earlier validation. Correction model
# must improve overall MAE and spike MAE without unacceptable normal-hour loss.
RULES=[{'method':method,'cutoff':cut,'strength':strength} for method in ('tail','weighted') for cut in (.10,.20,.30) for strength in (.25,.5,1.)]


def label(df,threshold):return (df.actual.to_numpy()*VAT>=threshold).astype(int)


def risk_fit(tr,f,threshold):
    y=label(tr,threshold)
    if np.min(np.bincount(y,minlength=2))<100:raise ValueError('Insufficient risk training examples')
    m=HistGradientBoostingClassifier(max_iter=120,learning_rate=.055,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=5,random_state=42,early_stopping=False)
    m.fit(tr[f],y,sample_weight=model_weights(tr));return m


def predictors(tr,eval_df,features):
    scores={t:risk_fit(tr,features,t).predict_proba(eval_df[features])[:,1] for t in THRESHOLDS}
    # Independent risk heads can cross; enforce the logical ordering. These
    # are still model scores, not calibrated probabilities.
    scores[50.]=np.minimum(scores[50.],scores[20.])
    tail=tr[label(tr,20.)==1]
    high=fit(tail,features,'absolute_error').predict(eval_df[features])*VAT
    w=model_weights(tr)*np.where(label(tr,20.)==1,3.,1.)
    reg=HistGradientBoostingRegressor(loss='absolute_error',max_iter=150,learning_rate=.055,max_leaf_nodes=24,min_samples_leaf=65,l2_regularization=4,random_state=42,early_stopping=False)
    reg.fit(tr[features],tr.actual,sample_weight=w)
    return pd.DataFrame({'origin':eval_df.origin,'target':eval_df.target,'risk20':scores[20.],'risk50':scores[50.],
                        'tail':high,'weighted':reg.predict(eval_df[features])*VAT})


def correction(base,risk,tail,weighted,rule):
    """Inputs VAT-inclusive. Upward-only, capped 25 snt/kWh, no realized price."""
    base,risk,tail,weighted=map(lambda x:np.asarray(x,dtype=float),(base,risk,tail,weighted))
    if not all(np.isfinite(x).all() for x in (base,risk,tail,weighted)) or not ((risk>=0)&(risk<=1)).all():raise ValueError('Invalid predictor')
    if rule['method'] not in ('tail','weighted') or not 0<=rule['cutoff']<=1 or not 0<=rule['strength']<=1:raise ValueError('Invalid correction rule')
    delta=(np.maximum(tail-base,0)*risk if rule['method']=='tail' else np.maximum(weighted-base,0))
    return base+np.where(risk>=rule['cutoff'],np.minimum(rule['strength']*delta,25.),0.)


def price_metrics(df,p):
    y=df.actual.to_numpy()*VAT;p=np.asarray(p);e=np.abs(p-y);high=y>=20;normal=~high
    return {'n':len(y),'mae':float(e.mean()),'rmse':float(np.sqrt(np.mean((p-y)**2))),'bias':float(np.mean(p-y)),
        'spike_n':int(high.sum()),'spike_mae':float(e[high].mean()) if high.any() else None,
        'normal_mae':float(e[normal].mean()) if normal.any() else None,
        'spike_contribution':float(e[high].sum()/len(e)),
        'correction_share':float((np.abs(p-df.base.to_numpy())>1e-8).mean()),
        'by_band':[{ 'band':name,'n':int(mask.sum()),'unique_hours':int(df.loc[mask,'target'].nunique()),
            'mae':float(e[mask].mean()) if mask.any() else None,'contribution':float(e[mask].sum()/len(e))}
             for name,mask in [('under20',normal),('20–30',(y>=20)&(y<30)),('30–50',(y>=30)&(y<50)),('50+',y>=50)]]}


def qualifies(b,c):
    return (c['mae']<=b['mae']*.99 and c['rmse']<=b['rmse'] and
            c['spike_mae']<=b['spike_mae']*.95 and c['normal_mae']<=b['normal_mae']*1.05)


def apply_rule(d,rule):return correction(d.base,d.risk20,d['tail'],d.weighted,rule)


def select_rule(val):
    base=price_metrics(val,val.base)
    variants=[(r,price_metrics(val,apply_rule(val,r))) for r in RULES]
    eligible=[(r,m) for r,m in variants if qualifies(base,m)]
    # Retain best MAE hypothesis even if gate fails, but label as research
    # only; no retrospective selection using later test outcomes.
    choice=min(eligible or variants,key=lambda x:x[1]['mae'])
    return choice[0],bool(eligible),choice[1],variants


def matched(base_df,extra):
    x=base_df.merge(extra,on=['origin','target'],validate='one_to_one')
    if len(x)!=len(base_df):raise ValueError('Incomplete paired model alignment')
    return x


def risk_results(val,test,full_val,full_test):
    result={}
    for t in THRESHOLDS:
        k='risk'+str(int(t));threshold=risk_threshold(label(full_val,t),full_val[k].to_numpy())
        def m(df):
            y=label(df,t);return {**event_metrics(y,df[k],threshold),'distinct_event_hours':int(df.loc[y==1,'target'].nunique()),'distinct_event_days':int(df.loc[y==1,'date'].nunique())}
        result[str(int(t))]={'threshold':threshold,'validation':m(val),'test':m(test),'full_validation':m(full_val),'full_test':m(full_test),
            'review_sample_adequate':int(full_test.loc[label(full_test,t)==1,'date'].nunique())>=10}
    return result


def run(as_of,output):
    _,d,_,issue,_=prepare(pd.Timestamp(as_of),refresh=False)
    d,audit=merge_outage_types(d)
    tr,val,tf,te,first_val,first_test=split(d,issue)
    bv=v2_pairs(val,fit(tr,FEATURES,'absolute_error').predict(val[FEATURES]));bt=v2_pairs(te,fit(tf,FEATURES,'absolute_error').predict(te[FEATURES]))
    for x in (bv,bt):x['base']=weights_prediction(x,FIXED)*VAT
    basev=price_metrics(bv,bv.base);baset=price_metrics(bt,bt.base)
    print('Baseline paired',basev['mae'],baset['mae'],'n',len(bt),flush=True)
    report={'as_of':as_of,'status':'research_only_no_production_change','test_target_days':int(bt.date.nunique()),'test_start':str(first_test.date()),'validation_start':str(first_val.date()),
        'baseline':{'validation':basev,'test':baset},'models':{},'notice_coverage':audit,'rules':RULES}
    for name,f in MODELS.items():
        ev=predictors(tr,val,f);et=predictors(tf,te,f)
        v=matched(bv,ev);t=matched(bt,et)
        rule,passed,m,allv=select_rule(v);test=price_metrics(t,apply_rule(t,rule))
        # Save aggregate metrics only, including a fixed rule for comparison.
        fullv=val[['origin','target','date','actual']].merge(ev,on=['origin','target'],validate='one_to_one')
        fullt=te[['origin','target','date','actual']].merge(et,on=['origin','target'],validate='one_to_one')
        selected={'selected_rule':rule,'validation_gate_passed':passed,'historical_gate_passed':passed and qualifies(baset,test),
            'validation':m,'test':test,'risk':risk_results(v,t,fullv,fullt),
            'validation_grid':[{'rule':r,'metrics':mm} for r,mm in allv]}
        report['models'][name]=selected
        print(name,'rule',rule,'gates',passed,selected['historical_gate_passed'],'validation',m['mae'],m['spike_mae'],m['normal_mae'],'test',test['mae'],test['spike_mae'],test['normal_mae'],flush=True)
        print('risk',name,{t:rr['full_test'] for t,rr in selected['risk'].items()},flush=True)
    passed=[(k,m) for k,m in report['models'].items() if m['validation_gate_passed']]
    primary=min(passed,key=lambda x:x[1]['validation']['mae'])[0] if passed else None
    report['selected_on_validation']=primary
    report['note']='Paired 1–5 day exact-weather archival forecasts plus archived V2 with different issue time. Prior inspected test; weather risk scores not calibrated; UMM rights outstanding and type code meanings unverified. No actual weather or price from future in predictors. Separate 50+ head is diagnostic if insufficient diverse event days. All thresholds and correction rule selected only using earlier validation; no automatic adoption.'
    save_json(Path(output),report);print('Saved',output,flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--as-of',required=True);p.add_argument('--output',default='evaluation/spike_price_experiment.json');a=p.parse_args();run(a.as_of,a.output)
