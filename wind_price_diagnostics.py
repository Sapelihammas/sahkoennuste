"""Private matched wind-error diagnostic conditional on observed price.
Only aggregated scores exported; realized price does not enter forecasts.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_wind_forecast import hourly_actual
from wind_hybrid_model import short_frame,load_regional,save
from wind_price_shadow import oof_own
from regional_wind_research import attach_regional, oof_normalized, VARIANTS, BASE_CACHE
from train_weather_challenger import split,v2_pairs
from forecast_extended import VAT

def summary(q,c):
    e=q[c].to_numpy()-q.wind_actual.to_numpy()
    return {'n':len(e),'distinct_hours':int(q.target.nunique()),'days':int(q.date.nunique()),'mae_mw':float(np.abs(e).mean()),'bias_mw':float(e.mean()),'rmse_mw':float(np.sqrt(np.mean(e**2)))}

def run():
    path=Path('evaluation/wind_price_experiment.json');report=json.loads(path.read_text())
    issue=pd.Timestamp(report['as_of']).tz_convert('Europe/Helsinki').tz_localize(None).normalize()
    base=pd.read_pickle(BASE_CACHE)
    d,_=attach_regional(base,'regional_wind_cache')
    d=oof_normalized(d,{'regional_power':VARIANTS['regional_power']})
    wind=short_frame(load_regional(),hourly_actual('history/wind_power.csv'))
    wind=oof_own(wind[wind.origin<issue])
    d=d.merge(wind[['origin','target','exact_run','own_mw']],on=['origin','target','exact_run'],how='left',validate='one_to_one')
    _,_,_,t,_,_=split(d,issue)
    pairs=v2_pairs(t,np.zeros(len(t)))
    q=t.merge(pairs[['origin','target']],on=['origin','target'],validate='one_to_one')
    cols=['original_wind','regional_power','own_mw']
    if len(q)!=report['frozen_ensemble']['test']['n']:raise ValueError('Historical diagnostic differs from price comparison')
    q=q.dropna(subset=['wind_actual']+cols)
    high=q.actual*VAT>=20
    # Conditional on realized prices for retrospective diagnosis only.
    report['wind_error_on_price_pairs']={name:{label:summary(z,col) for label,z in [('all',q),('price_under20',q[~high]),('price_at_least20',q[high]),('actual_wind_at_most2000',q[q.wind_actual<=2000])]} for name,col in [('original',cols[0]),('previous_regional',cols[1]),('new_own',cols[2])]}
    report['wind_error_diagnostics_note']='Matching the price test, evaluated only on hours with actual wind and all wind predictions. Outcome-conditioned grouping is descriptive; not a prediction-time feature or evidence of causality.'
    save(path,report)
    for k,m in report['wind_error_on_price_pairs'].items():print(k,m,flush=True)

if __name__=='__main__':run()
