"""Out-of-fold MW demand minus wind features, then private spike research.
Only interval measurements settled before each forecast block train MW models.
No observed target-hour consumption or wind enters risk-model predictors.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from ensemble_research import prepare,labels,event_metrics,risk_threshold
from train_weather_challenger import split, model_weights,save_json
from train_nordic_weather_shadow import FEATURES
from spike_outage_research import add_outages,fit_risk,qualifies,paired_metrics
from market_outage_features import GEN,BORDER

MW_FEATURES=['predicted_load_mw','predicted_wind_mw','predicted_net_load_mw']
LOAD_FEATURES=['temp','heating','day_temp','day_heating','hour_sin','hour_cos','weekday','weekend','holiday','season_sin','season_cos','lead']
WIND_FEATURES=['wind','wind_proxy','coastal_wind','wind_spread','day_wind_proxy','day_wind_variation','wind_recent_p95','season_sin','season_cos','lead']


def hourly_mw(path):
    d=pd.read_csv(path,usecols=['startTime','endTime','value'])
    a=pd.to_datetime(d.startTime,utc=True,format='mixed'); b=pd.to_datetime(d.endTime,utc=True,format='mixed')
    dur=((b-a)/pd.Timedelta(minutes=15)).to_numpy(); val=pd.to_numeric(d.value,errors='coerce').to_numpy()
    if not np.isin(dur,[1,2,4]).all():raise ValueError('Unexpected MW interval duration')
    # A few measurements are timestamped seconds off the settlement grid.
    # Discard them instead of inventing exact intervals or rounding across hours.
    good=(a==a.dt.floor('15min')).to_numpy();a=a[good];dur=dur[good];val=val[good]
    start=np.repeat(a.array.asi8,dur.astype(int))
    offset=np.concatenate([np.arange(int(i))*900_000_000_000 for i in dur])
    idx=pd.to_datetime(start+offset,utc=True)
    # In ambiguous overlapping bins discard both records; incomplete hours
    # are excluded below. Do not select one arbitrarily.
    s=pd.Series(np.repeat(val,dur.astype(int)),index=idx).sort_index()
    s=s[~s.index.duplicated(keep=False)]
    s=s.where(np.isfinite(s)&(s>=0))
    h=s.resample('h').agg(['mean','count'])
    return h['mean'].where(h['count']==4)


def attach_measurements(df,load,wind):
    out=df.copy()
    out['load_actual']=load.reindex(out.target).to_numpy()
    out['wind_actual']=wind.reindex(out.target).to_numpy()
    # Previous 90 days' observed wind production p95 is a lagged proxy for
    # the growing wind fleet, not installed capacity. Only earlier days.
    w=wind.copy()
    # 90-day quantile limited to observations before the current local day.
    q=w.rolling('90D',min_periods=24*30).quantile(.95)
    midnights=pd.DatetimeIndex(out.origin.unique()).tz_localize('Europe/Helsinki').tz_convert('UTC')
    q=q.reindex(midnights-pd.Timedelta(hours=1))
    lookup=pd.Series(q.to_numpy(),index=pd.DatetimeIndex(out.origin.unique()))
    out['wind_recent_p95']=out.origin.map(lookup)
    return out


def oof_mw(df):
    """Fixed quarterly refits; exclude all target dates >= block start."""
    out=df.copy(); blocks=out.origin.dt.to_period('Q').dt.start_time
    for c in MW_FEATURES:out[c]=np.nan
    for start in sorted(blocks.unique()):
        train=out[(out.date<start)&out.load_actual.notna()&out.wind_actual.notna()&out.wind_recent_p95.notna()]
        if train.date.nunique()<180:continue
        idx=out.index[blocks==start]
        if len(idx)==0:continue
        for target,features,col in [('load_actual',LOAD_FEATURES,MW_FEATURES[0]),('wind_actual',WIND_FEATURES,MW_FEATURES[1])]:
            m=HistGradientBoostingRegressor(max_iter=90,learning_rate=.07,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=4,early_stopping=False,random_state=42)
            m.fit(train[features],train[target],sample_weight=model_weights(train))
            out.loc[idx,col]=np.maximum(m.predict(out.loc[idx,features]),0)
        print('MW model block',pd.Timestamp(start).date(),'train days',train.date.nunique(),flush=True)
    out[MW_FEATURES[2]]=out[MW_FEATURES[0]]-out[MW_FEATURES[1]]
    return out


def run(as_of,output):
    _,data,_,issue,_=prepare(pd.Timestamp(as_of),refresh=False)
    load,wind=[hourly_mw('history/'+p+'.csv') for p in ('consumption','wind_power')]
    data=attach_measurements(data,load,wind)
    data=oof_mw(data).dropna(subset=MW_FEATURES)
    data,audit=add_outages(data)
    tr,val,tf,te,_,_=split(data,issue)
    models={'weather':FEATURES,'weather_net_demand':FEATURES+MW_FEATURES,
            'weather_outages':FEATURES+GEN+BORDER,'weather_outages_net_demand':FEATURES+GEN+BORDER+MW_FEATURES}
    report={'as_of':as_of,'status':'private_research_only','n_train':len(tr),'test_target_days':int(te.date.nunique()),'models':{},'mw_forecast_mae':{},'notice_coverage':audit}
    for name,f in models.items():
        pv=fit_risk(tr,f).predict_proba(val[f])[:,1];th=risk_threshold(labels(val),pv)
        pt=fit_risk(tf,f).predict_proba(te[f])[:,1]
        m={'threshold':th,'validation':event_metrics(labels(val),pv,th),'test':event_metrics(labels(te),pt,th),'paired_v2':paired_metrics(te,pt,th)}
        report['models'][name]=m
        print(name,m['validation'],m['test'],flush=True)
    for actual,pred in [('load_actual',MW_FEATURES[0]),('wind_actual',MW_FEATURES[1])]:
        x=te.dropna(subset=[actual,pred]);report['mw_forecast_mae'][pred]={'n':len(x),'mae_mw':round(float((x[actual]-x[pred]).abs().mean()),1)}
    x=te.dropna(subset=['load_actual','wind_actual']+MW_FEATURES)
    report['mw_forecast_mae'][MW_FEATURES[2]]={'n':len(x),'mae_mw':round(float((x.load_actual-x.wind_actual-x[MW_FEATURES[2]]).abs().mean()),1)}
    base=report['models']['weather'];eligible=[k for k,m in report['models'].items() if k!='weather' and qualifies(base['validation'],m['validation'])]
    selected=max(eligible,key=lambda k:report['models'][k]['validation']['average_precision']) if eligible else 'weather'
    report['validation_selected']=selected;report['historical_gate_passed']=selected!='weather' and qualifies(base['test'],report['models'][selected]['test'])
    report['note']='Earlier-only quarterly refits on observed Fingrid MW history. All models use identical matched rows (shorter training due to OOF warm-up). Historic measurements can be revised; archive vintages not independently preserved. Net demand subtracts only wind, not solar/import/hydro. Previously inspected test; no public UMM dependent models or forecast outputs.'
    save_json(Path(output),report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--as-of',required=True);p.add_argument('--output',default='evaluation/residual_demand_experiment.json');a=p.parse_args();run(a.as_of,a.output)
