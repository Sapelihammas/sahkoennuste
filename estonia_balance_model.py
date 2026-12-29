"""Chronological production/load forecasts for Estonia from actual
Elering measurements and archived GFS. No final balancing plan inputs.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from collect_estonia_weather import FEATURES as WEATHER
from train_weather_challenger import model_weights
from wind_hybrid_model import expected_hours

TZ='Europe/Helsinki'
DELAY=21
COMMON=['hour_sin','hour_cos','weekday','weekend','season_sin','season_cos','lead']
LOAD_F=['ee_temp','ee_heating','day_ee_temp','day_ee_heating','ee_load_mean28']
PROD_F=WEATHER+['day_'+c for c in WEATHER]+['ee_gen_mean28','ee_renewable_p95','ee_renewable_scaled','ee_nonrenewable_mean28']
HEADS={'load':COMMON+LOAD_F,'gen':COMMON+PROD_F,'direct_surplus':COMMON+LOAD_F+PROD_F+['ee_surplus_mean28']}
PRED=['ee_load_forecast_mw','ee_gen_forecast_mw','ee_direct_surplus_forecast_mw']
MODEL_FEATURES=['ee_load_forecast_mw','ee_gen_forecast_mw','ee_surplus_forecast_mw','fi_se_ee_net_load_proxy_mw']

def weather_features(base,w):
    keys=['origin','target','exact_run'];d=base.merge(w[keys+WEATHER],on=keys,how='left',validate='one_to_one')
    g=d.groupby(['origin','date','exact_run'])
    count=expected_hours(d.date)
    for k in WEATHER:d['day_'+k]=g[k].transform('mean').where(g[k].transform('count')==count)
    return d

def lag_features(d,actual):
    out=d.copy();a=actual.set_index('target').sort_index().asfreq('h')
    origins=pd.DatetimeIndex(out.origin.unique()).sort_values()
    cutoff=(origins-pd.Timedelta(days=DELAY)).tz_localize(TZ).tz_convert('UTC')-pd.Timedelta(hours=1)
    for key,col,days,typ in [('ee_load_mean28','ee_load_mw',28,'mean'),('ee_gen_mean28','ee_gen_mw',28,'mean'),
                             ('ee_nonrenewable_mean28','ee_nonrenewable_mw',28,'mean'),('ee_renewable_p95','ee_renewable_mw',90,'p95'),
                             ('ee_surplus_mean28','ee_surplus_mw',28,'mean')]:
        roll=a[col].rolling(f'{days}D',min_periods=int(days*24*.7))
        s=(roll.quantile(.95) if typ=='p95' else roll.mean()).reindex(cutoff)
        out[key]=out.origin.map(pd.Series(s.to_numpy(),index=origins))
    out['ee_renewable_scaled']=out.ee_wind_power_proxy*out.ee_renewable_p95
    return out

def oof(base,weather,actual):
    z=weather_features(base,weather);z=lag_features(z,actual)
    labelcols=['ee_load_mw','ee_gen_mw','ee_surplus_mw']
    z=z.merge(actual[['target',*labelcols]],on='target',how='left',validate='many_to_one')
    q=z[WEATHER].notna().all(axis=1)
    # Exact forecasts and earlier training-only fixed lead data must match
    # their original Finnish forecast flag. Missing forecast rows stay NaN.
    for c in PRED:z[c]=np.nan
    bs=z.origin.dt.to_period('Q').dt.start_time;audit=[]
    for b in sorted(bs.unique()):
        cut=pd.Timestamp(b)-pd.Timedelta(days=DELAY)
        tr=z[(z.date<cut)&q&z[labelcols].notna().all(axis=1)]
        mask=(bs==b)&q
        if tr.date.nunique()<90 or not mask.any():continue
        print('Estonia forecast refit',pd.Timestamp(b).date(),'last label',tr.date.max().date(),'training days',tr.date.nunique(),'predict rows',int(mask.sum()),flush=True)
        for k,fs in HEADS.items():
            fs=list(dict.fromkeys(fs))
            target='ee_surplus_mw' if k=='direct_surplus' else f'ee_{k}_mw'
            out=f'ee_{k}_forecast_mw'
            m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=75,learning_rate=.07,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=4,early_stopping=False,random_state=42)
            m.fit(tr[fs],tr[target],sample_weight=model_weights(tr));p=m.predict(z.loc[mask,fs])
            z.loc[mask,out]=p if k=='direct_surplus' else np.maximum(0,p)
        audit.append({'block':str(pd.Timestamp(b).date()),'training_label_end':str(tr.date.max().date()),'training_days':int(tr.date.nunique()),'training_rows':len(tr),'prediction_rows':int(mask.sum())})
    z['ee_component_surplus_forecast_mw']=z.ee_gen_forecast_mw-z.ee_load_forecast_mw
    return z[['origin','target','exact_run',*PRED,'ee_component_surplus_forecast_mw','ee_surplus_mean28']],audit

def attach_price(frame,forecast,selected):
    if selected not in ('ee_component_surplus_forecast_mw','ee_direct_surplus_forecast_mw'):raise ValueError('Unknown prior validation selection')
    cols=['ee_load_forecast_mw','ee_gen_forecast_mw',selected]
    z=frame.merge(forecast[['origin','target','exact_run',*cols]],on=['origin','target','exact_run'],how='left',validate='one_to_one')
    z=z.rename(columns={selected:'ee_surplus_forecast_mw'})
    z['fi_se_ee_net_load_proxy_mw']=z.fi_se_net_load_proxy_mw-z.ee_surplus_forecast_mw
    return z
