"""Public-weather risk of Finland's wind output <=2,000 MW.
Chronological model fits and probability calibration; no class reweighting.
All prediction features are forecast-weather/lagged capacity scale only.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from wind_hybrid_model import LOW,P95,expected_hours
from low_wind_model import FS,LOWER
from train_weather_challenger import model_weights
from ensemble_research import event_metrics,risk_threshold

RAW='wind_low_raw';PROB='wind_low_probability';REF='wind_low_point_reference'
REF_Q='wind_low_quantile_reference'
RISK_FEATURES=[PROB,'wind_low_day_mean_probability','wind_low_day_max_probability']
SYSTEM_FEATURES=['wind_low_net_load_risk_mw','wind_low_generation_outage_risk_mw','wind_low_import_limit_risk_mw']

def labels(d):
    if not d.actual.notna().all():raise ValueError('Missing actual wind for label')
    return (d.actual.to_numpy(float)<=LOW).astype(int)

def fit_classifier(tr):
    y=labels(tr)
    if np.min(np.bincount(y,minlength=2))<100:raise ValueError('Insufficient low and normal wind training examples')
    m=HistGradientBoostingClassifier(max_iter=120,learning_rate=.055,max_leaf_nodes=16,min_samples_leaf=65,l2_regularization=5,random_state=42,early_stopping=False)
    m.fit(tr[FS],y,sample_weight=model_weights(tr));return m

def fit_rows(d,cut):
    return d[(d.date<cut)&d.actual.notna()&d[P95].notna()&(d[P95]>0)]

def logit(p):
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid wind probability')
    p=np.clip(p,1e-5,1-1e-5);return np.log(p/(1-p))

def design(d,kind):
    lead=(d.lead.to_numpy(float)-3)/2
    if kind=='calibrated':return np.column_stack([logit(d[RAW]),lead])
    if kind=='point':return np.column_stack([d.own_mw.to_numpy()/1000,lead])
    if kind=='quantile':return np.column_stack([d.own_mw.to_numpy()/1000,d[LOWER].to_numpy()/1000,lead])
    raise ValueError('Unknown probability reference')

def calibration_rows(previous,cut):
    # Calibration uses only original exact-vintage *OOF* predictions from
    # already settled target dates. No current block labels or future dates.
    z=previous[(previous.date<cut)&(previous.date>=cut-pd.Timedelta(days=180))&(previous.exact_run==1)].dropna(subset=['actual',RAW])
    if z.date.nunique()<30:return z.iloc[:0]
    y=labels(z)
    if np.min(np.bincount(y,minlength=2))<100 or min(z.loc[y==0,'date'].nunique(),z.loc[y==1,'date'].nunique())<10:return z.iloc[:0]
    return z

def calibrate(previous,q,cut,references=False):
    tr=calibration_rows(previous,cut)
    raw=q[RAW].to_numpy(float)
    if not len(tr):
        return {PROB:raw,REF:np.full(len(q),np.nan),REF_Q:np.full(len(q),np.nan)},0
    values={}
    for col,kind in [(PROB,'calibrated'),(REF,'point'),(REF_Q,'quantile')]:
        if col!=PROB and not references:continue
        obs=tr.dropna(subset=['own_mw',LOWER]) if col!=PROB else tr
        if not len(obs) or len(np.unique(labels(obs)))!=2:continue
        model=LogisticRegression(C=1.,max_iter=1000,random_state=42)
        model.fit(design(obs,kind),labels(obs))
        values[col]=model.predict_proba(design(q,kind))[:,1]
    return values,int(tr.date.nunique())

def oof(d,references=False):
    out=d.copy();blocks=out.origin.dt.to_period('Q').dt.start_time
    for col in (RAW,PROB,REF,REF_Q):out[col]=np.nan
    out['wind_calibration_days']=0
    for start in sorted(blocks.unique()):
        tr=fit_rows(out,start)
        if tr.date.nunique()<180:continue
        idx=(blocks==start)&out[P95].notna()&(out[P95]>0)
        out.loc[idx,RAW]=fit_classifier(tr).predict_proba(out.loc[idx,FS])[:,1]
        scores,days=calibrate(out,out.loc[idx],start,references)
        for col,p in scores.items():out.loc[idx,col]=p
        out.loc[idx,'wind_calibration_days']=days
        print('Wind scarcity block',start.date(),'training',tr.date.nunique(),'calibration',days,flush=True)
    return out

def live(d,history,origin):
    q=d.copy();tr=fit_rows(history,origin)
    if tr.date.nunique()<180:raise ValueError('Insufficient training days')
    q[RAW]=fit_classifier(tr).predict_proba(q[FS])[:,1]
    scores,days=calibrate(history,q,origin)
    q[PROB]=scores[PROB];q['wind_calibration_days']=days
    return q

def score(d,col,threshold):
    y=labels(d);p=d[col].to_numpy(float);m=event_metrics(y,p,threshold)
    m.update({'log_loss':float(log_loss(y,p,labels=[0,1])),'mean_probability':float(p.mean()),'event_days':int(d.loc[y==1,'date'].nunique()),'days':int(d.date.nunique()),'origins':int(d.origin.nunique())})
    bins=[]
    for lo,hi in zip(np.arange(0,1,.1),np.arange(.1,1.1,.1)):
        mask=(p>=lo)&((p<hi) if hi<.99999 else (p<=1))
        if mask.any():bins.append({'lower':round(float(lo),2),'upper':round(float(hi),2),'n':int(mask.sum()),'mean_probability':float(p[mask].mean()),'event_fraction':float(y[mask].mean())})
    m['reliability']=bins
    return m

def add_risk_features(df,net=None,generation=None,import_limit=None):
    """Interactions are statistical proxies for supply stress, not physical
    reserve margin or estimates of the final flow-based import capacity."""
    z=df.sort_values(['origin','target']).copy()
    if z.duplicated(['origin','target']).any():raise ValueError('Duplicate forecast hours')
    if not np.isfinite(z[PROB]).all() or not z[PROB].between(0,1).all():raise ValueError('Invalid forecast probability')
    g=z.groupby(['origin','date'])[PROB]
    complete=(g.transform('count')==expected_hours(z.date))&(g.transform('size')==expected_hours(z.date))
    z[RISK_FEATURES[1]]=g.transform('mean').where(complete)
    z[RISK_FEATURES[2]]=g.transform('max').where(complete)
    if net is not None:
        z[SYSTEM_FEATURES[0]]=z[PROB]*z[net].clip(lower=0)
        z[SYSTEM_FEATURES[1]]=z[PROB]*z[generation].sum(axis=1)
        z[SYSTEM_FEATURES[2]]=z[PROB]*z[import_limit]
    return z.sort_index()
