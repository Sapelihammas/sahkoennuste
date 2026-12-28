"""Public-weather-only scarce-wind hypotheses. No actual target-hour
production or price enters any prediction feature; only training weights.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from wind_hybrid_model import SHORT_FEATURES,P95,LOW,predict,metrics,fit_model,expected_hours

FS=SHORT_FEATURES['regional_spatial']
WEIGHTS={'own_mw':1.,'low_weight_1p5':1.5,'low_weight_3':3.}
QUANTILE=.20
LOWER='wind_q20_raw'
MIN_LOWER='wind_q20_mw'
# Forecast-derived inputs for price risk, not actual wind measurements.
DOWNSIDE=['wind_q20_mw','wind_downside_mw','net_load_if_low_wind_mw','net_low_day_peak_mw']

def weights(tr,low_weight=1.):
    if low_weight<1:raise ValueError('Weight must be at least one')
    age=(tr.origin.max()-tr.origin).dt.days.to_numpy()
    return np.power(.5,age/540)*np.where(tr.exact_run==1,1.,.65)*np.where(tr.actual<=LOW,low_weight,1.)

def train(tr,low_weight=1.,quantile=None):
    if quantile is None and low_weight==1:return fit_model(tr,FS)
    kw={'loss':'absolute_error'} if quantile is None else {'loss':'quantile','quantile':quantile}
    m=HistGradientBoostingRegressor(**kw,max_iter=120,learning_rate=.065,max_leaf_nodes=20,min_samples_leaf=65,l2_regularization=4,early_stopping=False,random_state=42)
    m.fit(tr[FS],(tr.actual/tr[P95]).clip(0,1.35),sample_weight=weights(tr,low_weight))
    return m

def fit_candidates(tr,names=None):
    names=list(WEIGHTS)+[LOWER] if names is None else list(names)
    if not set(names).issubset({*WEIGHTS,LOWER}):raise ValueError("Unknown wind hypothesis")
    return {k:train(tr,quantile=QUANTILE) if k==LOWER else train(tr,WEIGHTS[k]) for k in names}

def oof(d,names=None):
    """Fixed quarterly refits, training label targets strictly before block."""
    names=list(WEIGHTS)+[LOWER] if names is None else list(names)
    out=d.copy();blocks=out.origin.dt.to_period('Q').dt.start_time
    for k in names:out[k]=np.nan
    for start in sorted(blocks.unique()):
        tr=out[(out.date<start)&out.actual.notna()&out[P95].notna()&(out[P95]>0)]
        if tr.date.nunique()<180:continue
        mask=(blocks==start)&out[P95].notna()&(out[P95]>0)
        q=out.loc[mask, :]
        for k,m in fit_candidates(tr,names).items():out.loc[mask,k]=predict(m,q,FS)
        print('Scarce-wind OOF',start.date(),tr.date.nunique(),flush=True)
    return out

def point_score(d,col):
    a=d.actual.to_numpy(float);p=d[col].to_numpy(float);low=a<=LOW
    m=metrics(d,p);e=p-a
    m['low_bias_mw']=float(e[low].mean()) if low.any() else None
    m['low_overestimate_mw']=float(np.maximum(e[low],0).mean()) if low.any() else None
    m['low_underestimate_mw']=float(np.maximum(-e[low],0).mean()) if low.any() else None
    return m

def qualifies(base,c):
    return (c['mae']<=base['mae']*1.05 and c['rmse']<=base['rmse']*1.05
        and c['low_mae']<=base['low_mae']*.97 and c['low_overestimate_mw']<base['low_overestimate_mw'])

def select(validation):
    """Only earlier wind validation determines the point variant. Prefer
    lower low-wind MAE subject to overall error guards; retain own if none."""
    base=point_score(validation,'own_mw')
    options={k:point_score(validation,k) for k in WEIGHTS}
    valid=[k for k in WEIGHTS if k!='own_mw' and qualifies(base,options[k])]
    return min(valid,key=lambda k:options[k]['low_mae']) if valid else 'own_mw',options

def lower_bound(raw,point):
    raw=np.asarray(raw,float);point=np.asarray(point,float)
    if not(np.isfinite(raw).all() and np.isfinite(point).all() and (point>=0).all()):raise ValueError('Invalid inputs to lower estimate')
    return np.clip(raw,0,point)

def quantile_score(d,q):
    a=d.actual.to_numpy(float);q=np.asarray(q,float);e=a-q
    if not np.isfinite(e).all():raise ValueError('Missing quantile predictions')
    # Below fraction is nominally 20%, not a calibrated guarantee.
    return {'n':len(a),'days':int(d.date.nunique()),'below_fraction':float((a<q).mean()),
            'pinball_mw':float(np.maximum(QUANTILE*e,(QUANTILE-1)*e).mean()),'mean_estimate_mw':float(q.mean())}

def downside(d,point_col,load_col):
    """All transforms use same-issue forecast quantities only."""
    z=d.sort_values(['origin','target']).copy()
    if z.duplicated(['origin','target']).any():raise ValueError('Duplicate forecast hour')
    z[MIN_LOWER]=lower_bound(z[LOWER],z[point_col])
    z['wind_downside_mw']=z[point_col]-z[MIN_LOWER]
    z['net_load_if_low_wind_mw']=z[load_col]-z[MIN_LOWER]
    g=z.groupby(['origin','date']).net_load_if_low_wind_mw
    complete=(g.transform('count')==expected_hours(z.date))&(g.transform('size')==expected_hours(z.date))
    z['net_low_day_peak_mw']=g.transform('max').where(complete)
    return z.sort_index()
