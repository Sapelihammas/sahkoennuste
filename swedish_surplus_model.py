"""Chronological forecasts of Swedish settlement production and consumption.
eSett Open Data https://opendata.esett.com/; actual consumption/production
are strictly historical labels, not target-hour risk inputs.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from train_weather_challenger import model_weights
from collect_esett_sweden import GROUPS

TZ='Europe/Helsinki'
DELAY=21
MODELS=('load','wind','nonwind')
COMMON=['hour_sin','hour_cos','weekday','weekend','season_sin','season_cos','lead']
PREDICTIONS=[f'{g}_{kind}_forecast_mw' for g in GROUPS for kind in MODELS]
SURPLUS=[f'{g}_surplus_forecast_mw' for g in GROUPS]
SURPLUS_FEATURES=PREDICTIONS+SURPLUS+['se_surplus_forecast_mw','fi_se_net_load_proxy_mw']
# No realized production, consumption, weather, price, nor contemporaneous
# cross-border flow in these predictors.

def attach_lags(frame,actual):
    """Lagged features read through origin minus DELAY full Finnish days.
    Queries are historical latest versions, not vintage archives.
    """
    out=frame.copy()
    s=actual.set_index('target').sort_index().asfreq('h')
    if s.index.tz is None or s.index.has_duplicates:raise ValueError('Invalid actual hour index')
    origins=pd.DatetimeIndex(out.origin.unique()).sort_values()
    cutoff=(origins-pd.Timedelta(days=DELAY)).tz_localize(TZ).tz_convert('UTC')-pd.Timedelta(hours=1)
    for g in GROUPS:
        for name,kind,days,method in [('load_mean28','load',28,'mean'),('wind_p95_90','wind',90,'p95'),('nonwind_mean28','nonwind',28,'mean')]:
            roll=s[f'{g}_{kind}_mw'].rolling(f'{days}D',min_periods=int(days*24*.7))
            vals=(roll.quantile(.95) if method=='p95' else roll.mean()).reindex(cutoff)
            out[f'{g}_{name}']=out.origin.map(pd.Series(vals.to_numpy(),index=origins))
        wind=f'{g}_wind'
        out[f'{g}_wind_scaled']=out[wind]*out[f'{g}_wind_p95_90']
    return out

def features(g,kind):
    w=f'{g}_wind'
    meteorology=['nordic_heating','day_nordic_heating','temp','day_temp']
    if kind=='load':return COMMON+meteorology+[f'{g}_load_mean28']
    if kind=='wind':return COMMON+[w,'day_'+w,f'{g}_wind_p95_90',f'{g}_wind_scaled']
    return COMMON+meteorology+[w,'day_'+w,f'{g}_nonwind_mean28',f'{g}_wind_p95_90']

def oof(frame,actual,delay=DELAY,min_days=90):
    if delay<DELAY:raise ValueError('Settlement reporting buffer cannot be reduced')
    d=attach_lags(frame,actual)
    labelcols=[f'{g}_{k}_mw' for g in GROUPS for k in MODELS]
    d=d.merge(actual[['target',*labelcols]],on='target',how='left',validate='many_to_one')
    for col in PREDICTIONS:d[col]=np.nan
    blocks=d.origin.dt.to_period('Q').dt.start_time
    audits=[]
    for b in sorted(blocks.unique()):
        # Reporting plus weekends/holidays and revisions buffer.
        cutoff=pd.Timestamp(b)-pd.Timedelta(days=delay)
        tr=d[(d.date<cutoff)&d[labelcols].notna().all(axis=1)]
        index=d.index[blocks==b]
        if tr.date.nunique()<min_days:continue
        valid=tr.origin.nunique()
        if not len(index):continue
        print('Swedish forecast refit',pd.Timestamp(b).date(),'last label',tr.date.max().date(),'training days',tr.date.nunique(),flush=True)
        for g in GROUPS:
            for k in MODELS:
                fs=features(g,k)
                m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=65,learning_rate=.075,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=4,early_stopping=False,random_state=42)
                m.fit(tr[fs],tr[f'{g}_{k}_mw'],sample_weight=model_weights(tr))
                d.loc[index,f'{g}_{k}_forecast_mw']=np.maximum(0,m.predict(d.loc[index,fs]))
        audits.append({'block':str(pd.Timestamp(b).date()),'training_label_end':str(tr.date.max().date()),'training_days':int(tr.date.nunique()),'training_origins':int(valid),'training_rows':len(tr)})
    for g in GROUPS:
        d[f'{g}_surplus_forecast_mw']=d[f'{g}_wind_forecast_mw']+d[f'{g}_nonwind_forecast_mw']-d[f'{g}_load_forecast_mw']
    d['se_surplus_forecast_mw']=d[SURPLUS].sum(axis=1,min_count=2)
    return d[['origin','target','exact_run',*PREDICTIONS,*SURPLUS,'se_surplus_forecast_mw']],audits

def attach_price(frame,forecast):
    cols=[*PREDICTIONS,*SURPLUS,'se_surplus_forecast_mw']
    z=frame.merge(forecast[['origin','target','exact_run',*cols]],on=['origin','target','exact_run'],how='left',validate='one_to_one')
    z['fi_se_net_load_proxy_mw']=z.predicted_net_load_mw-z.se_surplus_forecast_mw
    return z
