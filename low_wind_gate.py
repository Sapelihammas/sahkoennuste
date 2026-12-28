"""Forecast-only conditional shrinkage of own point toward scarce-wind model.
Fixed candidate grid evaluated on earlier validation; test not used for choice.
"""
import numpy as np
from low_wind_model import point_score,LOWER
GATED='gated_wind_mw'
GRID=[{'signal':signal,'threshold':th,'specialist':col} for signal,thresholds in [('own_mw',(2500.,3500.,4500.)),(LOWER,(1000.,1500.,2000.))] for th in thresholds for col in ('low_weight_1p5','low_weight_3')]

def gate(d,rule):
    """Lower own prediction only where *forecast*, not actual, signals scarcity.
    Weight tapers linearly to zero 1000 MW above the selected threshold.
    """
    if rule not in GRID:raise ValueError('Unknown gate rule')
    own=d.own_mw.to_numpy(float);special=d[rule['specialist']].to_numpy(float)
    factor=np.clip((rule['threshold']+1000-d[rule['signal']].to_numpy(float))/1000,0,1)
    return own+factor*np.minimum(0,special-own)

def choose(v):
    ref=point_score(v,'own_mw');results=[]
    for rule in GRID:
        q=v.assign(**{GATED:gate(v,rule)});m=point_score(q,GATED)
        # Tighten overall MAE guard to 2%; keep at least 3% reduction in
        # low-wind error and <=5% RMSE loss.
        passed=(m['mae']<=1.02*ref['mae'] and m['rmse']<=1.05*ref['rmse'] and m['low_mae']<=.97*ref['low_mae'] and m['low_overestimate_mw']<ref['low_overestimate_mw'])
        results.append({'rule':rule,'validation':m,'passed':bool(passed)})
    good=[r for r in results if r['passed']]
    return (min(good,key=lambda r:r['validation']['low_mae'])['rule'] if good else None),results
