"""Secondary exploratory compare direct surplus prediction vs component sum.
Uses the same eSett delay and quarterly OOF block cuts. No future measurements
in predictors. Not a production forecast.
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from wind_hybrid_model import save
from collect_esett_sweden import ROOT,GROUPS
from swedish_surplus_model import attach_lags,DELAY,COMMON,TZ
from train_weather_challenger import split,model_weights
from regional_wind_research import BASE_CACHE
from jao_capacity_research import PREP,ISSUE
from low_wind_research import BASE_FS

DIRECT='se_direct_surplus_forecast_mw'
NAIVE='se_delayed_surplus_mean28'
DS=COMMON+['nordic_heating','day_nordic_heating','temp','day_temp','se_north_wind','se_south_wind','day_se_north_wind','day_se_south_wind',
    'se_north_wind_scaled','se_south_wind_scaled','se_north_load_mean28','se_south_load_mean28','se_north_nonwind_mean28','se_south_nonwind_mean28',
    'se_north_wind_p95_90','se_south_wind_p95_90',NAIVE]
def direct_features(frame,actual):
    d=attach_lags(frame,actual)
    a=actual.set_index('target').sort_index();obs=a.se_north_surplus_mw+a.se_south_surplus_mw
    past=obs.rolling('28D',min_periods=24*21).mean()
    origins=pd.DatetimeIndex(d.origin.unique()).sort_values()
    cutoff=(origins-pd.Timedelta(days=DELAY)).tz_localize(TZ).tz_convert('UTC')-pd.Timedelta(hours=1)
    d[NAIVE]=d.origin.map(pd.Series(past.reindex(cutoff).to_numpy(),index=origins))
    d['se_actual_surplus_mw']=d.target.map(obs)
    return d

def run():
    base=pd.read_pickle(BASE_CACHE);a=pd.read_csv(ROOT/'sweden_hourly.csv',parse_dates=['target']);a.target=pd.to_datetime(a.target,utc=True)
    d=direct_features(base,a);d[DIRECT]=np.nan
    bs=d.origin.dt.to_period('Q').dt.start_time
    for b in sorted(bs.unique()):
        tr=d[(d.date<pd.Timestamp(b)-pd.Timedelta(days=DELAY))&d.se_actual_surplus_mw.notna()]
        if tr.date.nunique()<90:continue
        model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=90,learning_rate=.06,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=4,early_stopping=False,random_state=42)
        model.fit(tr[DS],tr.se_actual_surplus_mw,sample_weight=model_weights(tr))
        idx=d.index[bs==b];d.loc[idx,DIRECT]=model.predict(d.loc[idx,DS])
        print('Direct refit',pd.Timestamp(b).date(),flush=True)
    preds=d[['origin','target','exact_run',DIRECT,NAIVE]].copy()
    preds.to_pickle(ROOT/'direct_surplus_oof.pkl')
    prev,*_=pd.read_pickle(PREP);z=prev.merge(preds,on=['origin','target','exact_run'],validate='one_to_one')
    p=pd.read_pickle(ROOT/'swedish_surplus_oof.pkl')
    z=z.merge(p[['origin','target','exact_run','se_surplus_forecast_mw']],on=['origin','target','exact_run'],validate='one_to_one')
    _,v,_,t,_,_=split(z,ISSUE)
    raw=a.set_index('target');actual=raw.se_north_surplus_mw+raw.se_south_surplus_mw
    scores={}
    for k,q in [('validation',v),('test',t)]:
        q=q[q.date<ISSUE-pd.Timedelta(days=DELAY)].copy()
        q['observed']=q.target.map(actual)
        scores[k]={'n':len(q),'days':int(q.date.nunique()),'mae_mw':{col:float((q[col]-q.observed).abs().mean()) for col in (DIRECT,NAIVE,'se_surplus_forecast_mw')}}
    print('Direct MW score',scores,flush=True)
    save(ROOT/'direct_surplus_diagnostic.json',{'metrics':scores,'note':'Secondary exploratory diagnostic after comparing component errors. No target actual used as predictor.'})
if __name__=='__main__':run()
