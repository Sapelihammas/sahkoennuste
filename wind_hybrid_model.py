"""Weather-only wind power models and frozen hybrid calibration.
No municipal capacity artifact, market outage data, or realized weather.
Train on settled MW history strictly before the simulated issue/block.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from collect_gfs_runs import TZ,CACHE as GFS_CACHE,read_cached,seed_cache
from collect_regional_wind_weather import REGIONS,load as load_regional
from collect_ecmwf_wind import load as load_ecmwf
from collect_gfs_prior import load_prior
from evaluate_wind_forecast import hourly_actual,candidates,forecast_hours

CONFIG=Path('evaluation/wind_hybrid_config.json');REPORT=Path('evaluation/wind_hybrid_experiment.json')
P95='wind_recent_p95';LOW=2000.;SHORT_WEIGHTS={1:.75,2:.50};LONG_GROUPS={'6–8':(6,7,8),'9–11':(9,10,11),'12–14':(12,13,14)}
POWER=['power10','power12','power14','wind_mean','wind_spread','low_fraction','high_fraction','icing_proxy','day_power','ramp']
CAL=['hour_sin','hour_cos','season_sin','season_cos','lead',P95]
SPATIAL=[f'{r}_wind' for r in REGIONS]
SHORT_FEATURES={'regional_aggregate':POWER+CAL,'regional_spatial':POWER+CAL+SPATIAL}
DAILY_FEATURES=['wind_proxy','wind','coastal_wind','wind_spread','temp','power_max','power_min','power_std','lead','season_sin','season_cos',P95]


def save(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)


def curve(v,rated=12):
    v=np.asarray(v,float)
    if not(np.isfinite(v).all() and (v>=0).all()):raise ValueError('Invalid wind speed')
    return np.clip((v**3-27)/(rated**3-27),0,1)*np.clip((28-v)/5,0,1)


def clock(d):
    d=d.copy();d['origin']=pd.to_datetime(d.origin);d['target']=pd.to_datetime(d.target,utc=True)
    local=d.target.dt.tz_convert(TZ);d['date']=local.dt.tz_localize(None).dt.normalize();d['lead']=(d.date-d.origin).dt.days
    d['hour_sin']=np.sin(2*np.pi*local.dt.hour/24);d['hour_cos']=np.cos(2*np.pi*local.dt.hour/24)
    return seasons(d)


def seasons(d):
    d=d.copy();d['season_sin']=np.sin(2*np.pi*d.date.dt.dayofyear/365.25);d['season_cos']=np.cos(2*np.pi*d.date.dt.dayofyear/365.25);return d


def p95_for(d,observed):
    # Wind fleet growth proxy, not installed capacity. Only earlier days.
    out=d.copy();orig=pd.DatetimeIndex(out.origin.unique());cut=orig.tz_localize(TZ).tz_convert('UTC')-pd.Timedelta(hours=1)
    q=observed.sort_index().rolling('90D',min_periods=24*30).quantile(.95)
    lookup=pd.Series(q.reindex(cut).to_numpy(),index=orig);out[P95]=out.origin.map(lookup)
    # A missing hourly observation exactly at cutoff may produce NaN in reindex;
    # the complete hourly actual grid normally includes the last few days.
    # Only propagate a previously computed rolling statistic for <=72 hours.
    missing=out[P95].isna()
    if missing.any():
        q=q.dropna();fresh=pd.merge_asof(pd.DataFrame({'origin':orig,'cut':cut}).sort_values('cut'),q.rename('p').reset_index().rename(columns={q.index.name or 'index':'cut'}).sort_values('cut'),on='cut',direction='backward',tolerance=pd.Timedelta(hours=72))
        out.loc[missing,P95]=out.loc[missing,'origin'].map(fresh.set_index('origin').p)
    return out


def expected_hours(d):
    local=d.dt.tz_localize(TZ);return (local+pd.DateOffset(days=1)-local).dt.total_seconds()/3600


def short_frame(regional,observed):
    d=clock(regional);d=d[d.lead.between(1,5)].sort_values(['origin','target']).copy()
    if d.duplicated(['origin','target']).any():raise ValueError('Duplicate regional forecast')
    v=d[SPATIAL].to_numpy(float);t=d[[f'{r}_temp' for r in REGIONS]].to_numpy(float);rh=d[[f'{r}_rh' for r in REGIONS]].to_numpy(float)
    d['wind_mean']=v.mean(axis=1);d['wind_spread']=v.std(axis=1)
    for rated in (10,12,14):d[f'power{rated}']=curve(v,rated).mean(axis=1)
    d['low_fraction']=(v<3).mean(axis=1);d['high_fraction']=(v>23).mean(axis=1)
    d['icing_proxy']=(((t>=-10)&(t<=2)&(rh>=85))*curve(v)).mean(axis=1)
    g=d.groupby(['origin','date']).power12;d['day_power']=g.transform('mean').where(g.transform('size')==expected_hours(d.date))
    by=d.groupby('origin');d['ramp']=by.power12.diff().where(by.target.diff()==pd.Timedelta(hours=1))
    d=p95_for(d,observed);d['actual']=observed.reindex(d.target).to_numpy();return d.reset_index(drop=True)


def daily_actual(observed):
    a=observed.copy();idx=a.index.tz_convert(TZ);date=idx.tz_localize(None).normalize();g=pd.DataFrame({'date':date,'actual':a.to_numpy()}).groupby('date').actual.agg(['mean','count','size']);expected=expected_hours(pd.Series(g.index,index=g.index))
    return g['mean'].where((g['count']==expected)&(g['size']==expected))


def load_gfs(cache=GFS_CACHE):
    seed_cache(cache);p=Path(cache);parts=[]
    for f in sorted(p.glob('????-??-??.csv.gz')):
        d=read_cached(f,f.name[:10]);d['origin']=pd.Timestamp(f.name[:10]);d['exact_run']=1;parts.append(d)
    if not parts:raise ValueError('Missing GFS exact runs')
    return pd.concat(parts,ignore_index=True)


def daily_frame(weather,observed,min_lead=6,max_lead=14):
    d=clock(weather);d=d[d.lead.between(min_lead,max_lead)].copy()
    if d.duplicated(['origin','target']).any():raise ValueError('Duplicate daily source')
    g=d.groupby(['origin','date','lead','exact_run']);out=g[['wind_proxy','wind','coastal_wind','wind_spread','temp']].mean();out['power_max']=g.wind_proxy.max();out['power_min']=g.wind_proxy.min();out['power_std']=g.wind_proxy.std();out['hours']=g.size();out=out.reset_index();out=out[out.hours==expected_hours(out.date)].copy();out=seasons(out);out=p95_for(out,observed);out['actual']=daily_actual(observed).reindex(out.date).to_numpy();return out.reset_index(drop=True)


def select_train(d,cut,days):
    z=d[(d.date<cut)&d.actual.notna()&d[P95].notna()&(d[P95]>0)].copy()
    if z.date.nunique()<days:raise ValueError(f'Insufficient training dates (<{days})')
    return z


def fit_model(tr,features,daily=False):
    m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=100 if daily else 120,learning_rate=.065,max_leaf_nodes=12 if daily else 20,min_samples_leaf=20 if daily else 65,l2_regularization=4,early_stopping=False,random_state=42)
    age=(tr.origin.max()-tr.origin).dt.days.to_numpy();w=np.power(.5,age/540)*np.where(tr.exact_run==1,1.,.65)
    m.fit(tr[features],(tr.actual/tr[P95]).clip(0,1.35),sample_weight=w);return m


def predict(m,d,features):
    if d[P95].isna().any() or (d[P95]<=0).any():raise ValueError('Missing recent production scale')
    return np.clip(m.predict(d[features]),0,1.35)*d[P95].to_numpy()


def oof_short(d):
    out=d.copy();blocks=out.origin.dt.to_period('Q').dt.start_time
    for name in SHORT_FEATURES:out[name]=np.nan
    for start in sorted(blocks.unique()):
        if start<pd.Timestamp('2026-04-01'):continue
        tr=select_train(out,start,180);mask=(blocks==start)&out[P95].notna()
        for name,f in SHORT_FEATURES.items():out.loc[mask,name]=predict(fit_model(tr,f),out.loc[mask],f)
        print('Short MW fits',pd.Timestamp(start).date(),'train days',tr.date.nunique(),flush=True)
    return out


def metrics(d,p):
    if not len(d):return {'n':0,'origins':0,'days':0,'mae':None,'rmse':None,'bias':None,'low_mae':None,'low_n':0}
    a=d.actual.to_numpy(float);p=np.asarray(p,float);e=p-a;low=a<=LOW
    if not(np.isfinite(e).all()):raise ValueError('Invalid score values')
    return {'n':len(a),'origins':int(d.origin.nunique()),'days':int(d.date.nunique()),'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(e.mean()),'low_mae':float(np.abs(e[low]).mean()) if low.any() else None,'low_n':int(low.sum())}


def split(d,issue):
    test=issue-pd.Timedelta(days=70);val=test-pd.Timedelta(days=60)
    v=d[(d.exact_run==1)&(d.origin>=val)&(d.date<test)&d.actual.notna()];t=d[(d.exact_run==1)&(d.origin>=test)&(d.date<issue)&d.actual.notna()]
    return v,t,val,test


def residual_band(d,p):
    q=d.actual.to_numpy()-np.asarray(p);return [float(x) for x in np.quantile(q,[.10,.90])]


def coverage(d,p,band):
    y=d.actual.to_numpy();p=np.asarray(p);lo=np.maximum(0,p+band[0]);hi=np.maximum(lo,p+band[1]);return {'coverage':float(((y>=lo)&(y<=hi)).mean()),'mean_width_mw':float(np.mean(hi-lo))}


def report_short(d,issue,snapshots):
    o=oof_short(d);v,t,val,test=split(o,issue);names=list(SHORT_FEATURES);v=v.dropna(subset=names);t=t.dropna(subset=names)
    if min(v.origin.nunique(),t.origin.nunique())<30:raise ValueError('Insufficient short exact validation or test')
    results={n:{'validation':metrics(v,v[n]),'test':metrics(t,t[n]),'by_lead':{str(l):metrics(t[t.lead==l],t.loc[t.lead==l,n]) for l in range(1,6)}} for n in names}
    # Select by earlier overall MAE with low-wind guard; no test selection.
    baseline=results[names[0]]['validation'];eligible=[n for n in names if results[n]['validation']['low_mae']<=1.05*baseline['low_mae'] and results[n]['validation']['rmse']<=1.02*baseline['rmse']]
    chosen=min(eligible,key=lambda n:results[n]['validation']['mae']) if eligible else names[0]
    bands={str(i):residual_band(v[v.lead==i],v.loc[v.lead==i,chosen]) for i in range(1,6)}
    cov={str(i):coverage(t[t.lead==i],t.loc[t.lead==i,chosen],bands[str(i)]) for i in range(1,6)}
    parts=[]
    for origin,(r,p) in candidates(snapshots,issue.tz_localize('UTC')+pd.Timedelta(hours=8)).items():
        x=forecast_hours(p,r,origin);x['origin']=x.origin.dt.tz_localize(None);parts.append(x[['origin','target','forecast']].rename(columns={'forecast':'fingrid'}))
    pair=t.merge(pd.concat(parts,ignore_index=True),on=['origin','target'],validate='one_to_one') if parts else t.iloc[:0].assign(fingrid=np.nan)
    pair=pair[pair.lead.isin([1,2])].copy();w=pair.lead.map(SHORT_WEIGHTS);pair['blend']=pair[chosen]*(1-w)+pair.fingrid*w
    diag={k:metrics(pair,pair[col]) for k,col in [('own',chosen),('fingrid','fingrid'),('fixed_blend','blend')]};diag['note']='Short diagnostic using genuinely recorded operator snapshots and reconstructed own forecasts. Fixed weights not fitted to this sample; no promotion.'
    report={'models':results,'selected_on_validation':chosen,'validation_days':int(v.date.nunique()),'test_days':int(t.date.nunique()),'by_lead_interval_test':cov,'operator_short_diagnostic':diag}
    print('Short selected',chosen,results[chosen],flush=True);print('Short blend diagnostic',diag,flush=True)
    return report,chosen,bands


def match_daily(g,e):
    k=['origin','date','lead'];common=g[k].merge(e[k],on=k,validate='one_to_one');a=g.merge(common,on=k,validate='one_to_one').sort_values(k).reset_index(drop=True);b=e.merge(common,on=k,validate='one_to_one').sort_values(k).reset_index(drop=True)
    if not a[k].equals(b[k]) or not np.allclose(a.actual,b.actual,equal_nan=True):raise ValueError('Daily source mismatch')
    return a,b


def older_daily(observed):
    # Genuine fixed-offset archived GFS 5–6-day forecasts; training only.
    # Do not relabel them to long leads or use realized weather.
    seed_cache(GFS_CACHE);return daily_frame(load_prior(),observed,5,6)


def daily_predictions(trg,tre,g,e,cut):
    mg=fit_model(select_train(trg,cut,70),DAILY_FEATURES,daily=True);me=fit_model(select_train(tre,cut,70),DAILY_FEATURES,daily=True)
    return g[['origin','date','lead','actual']].assign(gfs=predict(mg,g,DAILY_FEATURES),ecmwf=predict(me,e,DAILY_FEATURES))


def long_weights(v):
    w={};grid={}
    for group,leads in LONG_GROUPS.items():
        q=v[v.lead.isin(leads)];base=metrics(q,q.gfs);options=[]
        for f in (0.,.25,.5,.75,1.):
            m=metrics(q,(1-f)*q.gfs+f*q.ecmwf);options.append({'weight':f,'metrics':m})
        if q.origin.nunique()<15:chosen=0.
        else:chosen=min((x for x in options if x['metrics']['rmse']<=base['rmse']*1.001),key=lambda x:x['metrics']['mae'])['weight']
        for i in leads:w[str(i)]=chosen
        grid[group]=options
    return w,grid


def long_variant(g,e,issue,older=None):
    g,e=match_daily(g,e);v,t,val,test=split(g,issue)
    # Same keys, exact original runs, and same target outcomes in both models.
    idx=v.index;ev=e.loc[idx];et=e.loc[t.index]
    if min(v.origin.nunique(),t.origin.nunique())<15:raise ValueError('Insufficient exact matched 6–14 day dates')
    tg,te=g,e
    if older is not None:
        tg=pd.concat([older,g],ignore_index=True);te=pd.concat([older,e],ignore_index=True)
    a=daily_predictions(tg,te,v,ev,val);b=daily_predictions(tg,te,t,et,test);weights,grid=long_weights(a)
    for q in (a,b):
        w=q.lead.astype(str).map(weights);q['blend']=(1-w)*q.gfs+w*q.ecmwf;q['fixed_blend']=.5*q.gfs+.5*q.ecmwf
    bands={k:residual_band(a[a.lead.isin(leads)],a.loc[a.lead.isin(leads),'blend']) for k,leads in LONG_GROUPS.items()}
    out={'matched_origins':int(g.origin.nunique()),'validation_origins':int(a.origin.nunique()),'test_origins':int(b.origin.nunique()),'models':{},'weights':weights,'validation_grid':grid,'interval_test':{}}
    for n in ('gfs','ecmwf','blend','fixed_blend'):out['models'][n]={'validation':metrics(a,a[n]),'test':metrics(b,b[n]),'by_group':{k:metrics(b[b.lead.isin(l)],b.loc[b.lead.isin(l),n]) for k,l in LONG_GROUPS.items()}}
    for k,l in LONG_GROUPS.items():out['interval_test'][k]=coverage(b[b.lead.isin(l)],b.loc[b.lead.isin(l),'blend'],bands[k])
    fixed_bands={k:residual_band(a[a.lead.isin(leads)],a.loc[a.lead.isin(leads),'fixed_blend']) for k,leads in LONG_GROUPS.items()}
    out['fixed_interval_test']={k:coverage(b[b.lead.isin(l)],b.loc[b.lead.isin(l),'fixed_blend'],fixed_bands[k]) for k,l in LONG_GROUPS.items()}
    print('Long variant',('seasonal_prior' if older is not None else 'exact_only'),'validation',out['models']['blend']['validation'],'test',out['models']['blend']['test'],'weights',weights,flush=True);return out,weights,bands,fixed_bands


def report_long(g,e,issue,older):
    candidates={'exact_only':long_variant(g,e,issue),'seasonal_prior':long_variant(g,e,issue,older)}
    chosen=min(candidates,key=lambda k:candidates[k][0]['models']['blend']['validation']['mae'])
    out,w,b,fixed=candidates[chosen];return {'selected_training':chosen,'variants':{k:v[0] for k,v in candidates.items()},'selected':out},w,b,fixed,chosen


def research(as_of,output=REPORT,config_path=CONFIG):
    issue=pd.Timestamp(as_of).tz_convert(TZ).tz_localize(None).normalize();obs=hourly_actual('history/wind_power.csv');obs=obs[obs.index<pd.Timestamp(as_of).tz_convert('UTC')]
    short=short_frame(load_regional(),obs);short=short[short.origin<=issue]
    report_s,choice,bs=report_short(short,issue,'history/wind_forecast_snapshots')
    g=daily_frame(load_gfs(),obs);e=daily_frame(load_ecmwf(),obs);g=g[g.origin<=issue];e=e[e.origin<=issue];report_l,w,bl,fb,training=report_long(g,e,issue,older_daily(obs))
    cfg={'version':'wind_hybrid_v1','calibration_as_of':as_of,'short_model':choice,'operator_weight_by_lead':{str(k):v for k,v in SHORT_WEIGHTS.items()},'short_signed_error_band':bs,'long_training_variant':training,'long_ecmwf_weight_by_lead':w,'long_signed_error_band':bl,'long_fixed_ecmwf_weight':.5,'long_fixed_signed_error_band':fb,'note':'Operator weights fixed engineering hypothesis, not optimized from tiny archive. Own and daily weather models chosen only on earlier validation; empirical interval nominal 80% from validation, not guaranteed. No production promotion.'}
    result={'as_of':as_of,'status':'research_only','short':report_s,'long':report_l,'note':'Retrospective test of original weather vintages; chronological earlier MW outcomes. Weather models representative regions and p95 production-scale proxy, no capacity or outage private artifacts. Repeated leads share days, do not claim independent confirmation.'}
    save(output,result);save(config_path,cfg);return result,cfg

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--as-of',required=True);a=p.parse_args();research(a.as_of)
