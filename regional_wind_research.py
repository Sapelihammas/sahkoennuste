"""Private matched research: capacity-normalized and regional GFS MW models.
Forecast training uses settled data before each quarterly block. No realized
weather, test-based choice or production publishing. Aggregate results only.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from forecast_extended import VAT,TZ
from ensemble_research import prepare,weights_prediction,FIXED
from train_weather_challenger import split,fit,v2_pairs,save_json,model_weights
from train_nordic_weather_shadow import FEATURES
from spike_system_context import attach_capacity,CAP_FEATURES,merge_outage_types,TOTAL,TYPE_FEATURES
from residual_demand_research import hourly_mw,attach_measurements,oof_mw,MW_FEATURES,WIND_FEATURES
from net_demand_price_research import add_net_shape,SHAPE,assert_same_pairs,verify_reference
from spike_price_research import predictors,matched,price_metrics,apply_rule,select_rule,qualifies,risk_results
from collect_regional_wind_weather import REGIONS,REGION_COLS,load as load_regional

CAP=CAP_FEATURES[0]; WIND=MW_FEATURES[1]; LOAD=MW_FEATURES[0]; NET=MW_FEATURES[2]
BASE_CACHE=Path('experiments/regional_wind_base.pkl')
WEIGHTS=Path('experiments/artifacts/joined/annual_spatial_weights.csv')
CURVE_FEATURES=['region_speed','region_spread','region_power10','region_power12','region_power14',
                'region_low_wind','region_high_wind','region_icing_proxy','region_day_power','region_power_ramp']
SPEED_FEATURES=[f'{r}_wind' for r in REGIONS]
NORM_FEATURES=WIND_FEATURES+[CAP,'p95_fraction']
VARIANTS={'capacity_normalized':NORM_FEATURES,'regional_power':NORM_FEATURES+CURVE_FEATURES,
          'regional_power_spatial':NORM_FEATURES+CURVE_FEATURES+SPEED_FEATURES,
          'regional_low_wind':NORM_FEATURES+CURVE_FEATURES+SPEED_FEATURES}


def curve(speed,rated=12.):
    """Approximate normalized turbine curve, not a measured turbine specification.
    Smooth high-speed taper avoids treating every wind turbine as shutting off
    simultaneously. Fit downstream model against measured aggregate MW.
    """
    v=np.asarray(speed,float)
    if rated<=3 or not (np.isfinite(v).all() and (v>=0).all()):raise ValueError('Invalid turbine proxy inputs')
    return np.clip((v**3-3**3)/(rated**3-3**3),0,1)*np.clip((28-v)/5,0,1)


def regional_weights(origins,path=WEIGHTS):
    w=pd.read_csv(path);mapping={city:r for r,(_,_,cities) in REGIONS.items() for city in cities}
    if w.duplicated(['year','city']).any() or not set(w.city).issubset(mapping) or not np.isfinite(w.share).all() or (w.share<0).any():raise ValueError('Invalid historical municipal weights')
    w['region']=w.city.map(mapping);group=w.pivot_table(index='year',columns='region',values='share',aggfunc='sum',fill_value=0).reindex(columns=list(REGIONS),fill_value=0)
    if not np.allclose(group.sum(axis=1),1.,atol=.00001):raise ValueError('Regional shares do not sum to one')
    # Previous calendar year only; the original vintages of the underlying
    # proxy are not independently archived, even with this conservative lag.
    years=pd.DatetimeIndex(origins).year-1
    m=group.reindex(years).to_numpy(float)
    if not np.isfinite(m).all():raise ValueError('Missing prior-year regional weights')
    return m


def region_features(d,weights_path=WEIGHTS):
    out=d.copy();w=regional_weights(out.origin,weights_path)
    v=out[SPEED_FEATURES].to_numpy(float)
    t=out[[f'{r}_temp' for r in REGIONS]].to_numpy(float);rh=out[[f'{r}_rh' for r in REGIONS]].to_numpy(float)
    out['region_speed']=(v*w).sum(axis=1)
    out['region_spread']=np.sqrt((w*(v-out.region_speed.to_numpy()[:,None])**2).sum(axis=1))
    for rated in (10,12,14):out[f'region_power{rated}']=(w*curve(v,rated)).sum(axis=1)
    out['region_low_wind']=(w*(v<3)).sum(axis=1);out['region_high_wind']=(w*(v>23)).sum(axis=1)
    # Ground-level cold/humidity exposure proxy only; no observed blade icing.
    out['region_icing_proxy']=(w*((t>=-10)&(t<=2)&(rh>=85))*curve(v)).sum(axis=1)
    out=out.sort_values(['origin','target']);g=out.groupby(['origin','date']).region_power12
    local=out.date.dt.tz_localize(TZ);expected=(local+pd.DateOffset(days=1)-local).dt.total_seconds()/3600
    out['region_day_power']=g.transform('mean').where(g.transform('size')==expected)
    g=out.groupby('origin');out['region_power_ramp']=g.region_power12.diff().where(g.target.diff()==pd.Timedelta(hours=1))
    return out.sort_index()


def oof_normalized(d,variants=VARIANTS):
    """Capacity factor uses the known lagged capacity proxy at each origin.
    Fit to a clipped capacity-proxy range with a 10% allowance for growth
    since lag date (not a true physical nameplate/availability bound).
    """
    out=d.copy();blocks=out.origin.dt.to_period('Q').dt.start_time
    for name in variants:out[name]=np.nan
    for start in sorted(blocks.unique()):
        tr=out[(out.date<start)&out.wind_actual.notna()&out[CAP].notna()&out.wind_recent_p95.notna()&out.load_actual.notna()]
        if tr.date.nunique()<180:continue
        idx=out.index[blocks==start];pred=out.loc[idx]
        for name,fs in variants.items():
            m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=120,learning_rate=.065,max_leaf_nodes=20,min_samples_leaf=65,l2_regularization=4,early_stopping=False,random_state=42)
            y=(tr.wind_actual/tr[CAP]).clip(0,1.10)
            # Emphasize scarce-wind training events; choose only on earlier validation.
            weights=model_weights(tr)*np.where((y<=.20)&(name=='regional_low_wind'),1.75,1.)
            m.fit(tr[fs],y,sample_weight=weights)
            out.loc[idx,name]=np.clip(m.predict(pred[fs]),0,1.10)*pred[CAP]
        print('Wind normalized block',pd.Timestamp(start).date(),'train days',tr.date.nunique(),flush=True)
    return out


def mw_metrics(d,p):
    a=d.wind_actual.to_numpy();p=np.asarray(p);e=p-a;low=a<=.20*d[CAP].to_numpy()
    return {'n':len(a),'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(e.mean()),
        'low_n':int(low.sum()),'low_mae':float(np.abs(e[low]).mean()) if low.any() else None,
        'low_bias':float(e[low].mean()) if low.any() else None,
        'net_mae':float(np.abs(d.load_actual.to_numpy()-a-(d[LOAD].to_numpy()-p)).mean())}


def by_lead(d,p):
    return {str(l):mw_metrics(d[d.lead==l],np.asarray(p)[d.lead==l]) for l in sorted(d.lead.unique())}


def wind_gate(b,c):
    a=b['overall'];m=c['overall']
    return (m['mae']<=.97*a['mae'] and m['rmse']<=a['rmse'] and
        m['low_mae'] is not None and a['low_mae'] is not None and m['low_mae']<=1.05*a['low_mae'] and
        all(c['lead'][l]['mae']<=1.05*k['mae'] for l,k in b['lead'].items()))


def wind_summary(d,p):return {'overall':mw_metrics(d,p),'lead':by_lead(d,p)}


def base_prepare(as_of,cache=BASE_CACHE):
    _,d,_,issue,_=prepare(pd.Timestamp(as_of),refresh=False)
    load,wind=[hourly_mw('history/'+p+'.csv') for p in ('consumption','wind_power')]
    d=attach_measurements(d,load,wind);d,ca=attach_capacity(d)
    d['p95_fraction']=d.wind_recent_p95/d[CAP]
    # Original benchmark matches the previous experiment before regional join.
    d=oof_mw(d)
    d['original_wind']=d[WIND]
    # Optional run while the more granular archive is downloading.
    d=oof_normalized(d,{'full_capacity_normalized':NORM_FEATURES})
    cache=Path(cache);d.to_pickle(cache)
    _,v,_,t,_,_=split(d,issue)
    report={}
    for name in ('original_wind','full_capacity_normalized'):
        report[name]={}
        for k,x in [('validation',v),('test',t)]:
            x=x.dropna(subset=[name,'wind_actual','load_actual',LOAD,CAP]);report[name][k]=wind_summary(x,x[name]);print('Initial',name,k,report[name][k]['overall'],flush=True)
    save_json(Path('experiments/regional_wind_initial.json'),report)
    print('Saved prepared MW research cache',len(d),'rows',flush=True)
    return d


def attach_regional(d,cache):
    r=load_regional(cache);x=d.merge(r,on=['origin','target','exact_run'],how='left',validate='one_to_one',indicator=True)
    if x.loc[x.exact_run==1,'_merge'].ne('both').any():raise ValueError('Missing exact regional forecast rows')
    audit={'input_rows':len(x),'matched_rows':int((x._merge=='both').sum()),'older_missing':int((x._merge!='both').sum()),'exact_origins':int(x.loc[x.exact_run==1,'origin'].nunique())}
    x=x[x._merge=='both'].drop(columns='_merge').reset_index(drop=True)
    return region_features(x),audit


def compare_official(d,wind_columns,root='history/wind_forecast_snapshots'):
    """Short, genuinely recorded Fingrid snapshot comparison. Same 08 UTC issue
    cutoff, no prediction received later, complete 4 quarter hours per hour.
    Never use a later vintage in the historical test or extrapolate 72h coverage.
    """
    parts=[]
    for p in sorted(Path(root).glob('*.csv')):
        s=pd.read_csv(p);s['retrieved_at']=pd.to_datetime(s.retrieved_at,utc=True,format='mixed');s['target']=pd.to_datetime(s.target,utc=True,format='mixed')
        if s.retrieved_at.nunique()!=1 or s.target.duplicated().any() or not np.isfinite(s.wind_mw).all() or (s.wind_mw<0).any():raise ValueError('Invalid Fingrid snapshot')
        received=s.retrieved_at.iloc[0];origin=received.tz_localize(None).normalize();cutoff=origin.tz_localize('UTC')+pd.Timedelta(hours=8)
        if received>cutoff or cutoff-received>pd.Timedelta(hours=12):continue
        h=s[(s.target>=received)&(s.target==s.target.dt.floor('15min'))].set_index('target').wind_mw.resample('h').agg(['mean','count'])
        h=h[h['count']==4].reset_index().rename(columns={'mean':'fingrid_mw'});h['origin']=origin;h['received']=received;parts.append(h[['origin','target','received','fingrid_mw']])
    if not parts:return {'status':'no_snapshots'}
    x=pd.concat(parts).sort_values('received').drop_duplicates(['origin','target'],keep='last')
    q=d.merge(x,on=['origin','target'],validate='one_to_one').dropna(subset=['wind_actual','load_actual',LOAD,CAP]+wind_columns)
    if q.empty:return {'status':'no_settled_pairs'}
    return {'status':'short_sample_diagnostic','origins':int(q.origin.nunique()),'days':int(q.date.nunique()),'n':len(q),
        'models':{n:wind_summary(q,q[n]) for n in ['fingrid_mw']+wind_columns},'note':'Same-day snapshots received at or before 08 UTC; partial 72-hour coverage; short sample cannot establish superiority.'}


def price_comparison(d,base_data,as_of,selected,issue):
    """Only validation-selected MW model enters price-tail comparison.
    Use unchanged original ensemble, matched price pairs and validation rule grid.
    Compare original OOF MW shape on the same matched training period.
    """
    old_report=json.loads(Path('evaluation/spike_price_experiment.json').read_text())
    tr,v,tf,t,_,_=split(base_data,issue)
    bv=v2_pairs(v,fit(tr,FEATURES,'absolute_error').predict(v[FEATURES]));bt=v2_pairs(t,fit(tf,FEATURES,'absolute_error').predict(t[FEATURES]))
    for x in (bv,bt):x['base']=weights_prediction(x,FIXED)*VAT
    bm={k:price_metrics(x,x.base) for k,x in [('validation',bv),('test',bt)]};verify_reference(old_report,bm['validation'],bm['test'],as_of)
    # Both original and challenger MW inputs are present on the same rows.
    x=d.dropna(subset=[selected,LOAD,'original_wind',CAP]).copy();x,audit=merge_outage_types(x)
    result={'frozen_ensemble':bm,'previous_classified':{k:old_report['models']['classified_outages'][k] for k in ('validation','test')},'models':{},'matched_training_rows':None,'notice_coverage':audit}
    for label,col in [('matched_original_wind','original_wind'),('selected_regional_wind',selected)]:
        z=x.copy();z[WIND]=z[col];z[NET]=z[LOAD]-z[WIND];z=add_net_shape(z)
        trm,vm,tfm,tm,_,_=split(z,issue);assert_same_pairs(v,vm);assert_same_pairs(t,tm)
        result['matched_training_rows']=[len(trm),len(tfm)]
        fs=FEATURES+TOTAL+TYPE_FEATURES+MW_FEATURES+SHAPE
        ev=predictors(trm,vm,fs);et=predictors(tfm,tm,fs);a=matched(bv,ev);b=matched(bt,et)
        rule,passed,metric,_=select_rule(a);test=price_metrics(b,apply_rule(b,rule))
        fullv=vm[['origin','target','date','actual']].merge(ev,on=['origin','target'],validate='one_to_one');fullt=tm[['origin','target','date','actual']].merge(et,on=['origin','target'],validate='one_to_one')
        result['models'][label]={'rule':rule,'validation':metric,'test':test,'validation_gate_vs_ensemble':passed,'risk':risk_results(a,b,fullv,fullt)}
        print('Price',label,'val',metric['mae'],'test',test['mae'],'spike',test['spike_mae'],flush=True)
    a=result['models']['matched_original_wind'];b=result['models']['selected_regional_wind'];prev=result['previous_classified']
    result['historical_gate_passed']=all(qualifies(ref[k],b[k]) for ref in (a,prev) for k in ('validation','test'))
    return result


def run(as_of,output,cache,base_cache=BASE_CACHE,skip_price=False):
    base=pd.read_pickle(base_cache) if Path(base_cache).exists() else base_prepare(as_of,base_cache)
    issue=pd.Timestamp(as_of).tz_convert(TZ).tz_localize(None).normalize()
    if base.origin.max()>issue:raise ValueError('Prepared cache includes future issues')
    d,audit=attach_regional(base,cache)
    # Refit benchmark on common older training rows before normalizing MW;
    # it has same weather, outcome, and forecast dates as regional candidates.
    d=oof_mw(d);d['matched_wind']=d[WIND];d=oof_normalized(d)
    d['regional_blend']=.5*d.matched_wind+.5*d.regional_power_spatial
    _,v,_,t,_,_=split(d,issue)
    _,bv,_,bt,_,_=split(base,issue);assert_same_pairs(bv,v);assert_same_pairs(bt,t)
    names=['original_wind','full_capacity_normalized','matched_wind']+list(VARIANTS)+['regional_blend']
    v=v.dropna(subset=names+['wind_actual','load_actual',LOAD,CAP]);t=t.dropna(subset=names+['wind_actual','load_actual',LOAD,CAP])
    report={'as_of':as_of,'status':'private_research_no_production_change','coverage':audit,'validation_pairs':len(v),'test_pairs':len(t),'models':{},'selection':'Earlier MW validation only, gate >=3% MAE reduction, no RMSE deterioration, low wind and each lead <=105% reference; choose best validation MAE among qualifying, otherwise diagnostic best.'}
    for name in names:
        report['models'][name]={'validation':wind_summary(v,v[name]),'test':wind_summary(t,t[name])}
        print('Wind',name,'val',report['models'][name]['validation']['overall'],'test',report['models'][name]['test']['overall'],flush=True)
    ref=report['models']['matched_wind'];orig=report['models']['original_wind']
    choices=list(VARIANTS)+['regional_blend'];eligible=[]
    for name in choices:
        m=report['models'][name];m['validation_gate_passed']=all(wind_gate(r['validation'],m['validation']) for r in (ref,orig));m['test_gate_passed']=all(wind_gate(r['test'],m['test']) for r in (ref,orig));
        if m['validation_gate_passed']:eligible.append(name)
    selected=min(eligible or choices,key=lambda k:report['models'][k]['validation']['overall']['mae'])
    report['selected_on_validation']=selected;report['wind_historical_gate_passed']=selected in eligible and report['models'][selected]['test_gate_passed']
    report['official_snapshot_comparison']=compare_official(d,['original_wind',selected])
    report['note']='Exact run validation and historical test previously inspected. Older fixed-lead forecast archive train only. Capacity is 30-day-lagged and retrospectively revised; municipal shares are previous-year proxy, original vintages unverified. Ground-temperature/humidity proxy is not measured blade icing. No UMM-dependent model, raw records or per-hour forecasts published.'
    save_json(Path(output),report);print('Selected wind',selected,report['wind_historical_gate_passed'],flush=True)
    if not skip_price:
        report['price_comparison']=price_comparison(d,base,as_of,selected,issue);save_json(Path(output),report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--as-of',required=True);p.add_argument('--output',default='evaluation/regional_wind_experiment.json');p.add_argument('--cache',default='regional_wind_cache');p.add_argument('--prepare-base',action='store_true');p.add_argument('--skip-price',action='store_true');a=p.parse_args()
    if a.prepare_base:base_prepare(a.as_of)
    else:run(a.as_of,a.output,a.cache,skip_price=a.skip_price)
