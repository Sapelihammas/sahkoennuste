"""Private prospective 6–14 day and next-six-full-month research archive.
Records the existing price/calendar-only baseline and only genuinely received
NUCS scenario features. No untrained price correction is invented. Review
settled targets, source coverage and independent delivery periods before fitting.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from collect_nucs_forecast import PRIVATE,Receipts,utc
from forecast_extended import TZ,VAT,local_daily,complete_months,daily_outlook,monthly_outlook
from train_weather_challenger import load_prices
from wind_hybrid_model import save

VERSION='nucs_long_baseline_v1'
SNAPS=PRIVATE/'shadow'
REPORT=PRIVATE/'shadow_review.json'
FEATURES=['import_mean_mw','import_min_mw','export_mean_mw','min_np_mw','max_np_mw','domain_width_mw','forced_export_fraction','reference_fraction','week_fraction']


def hours(start,end):
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    if start.tzinfo is not None or end.tzinfo is not None or start!=start.normalize() or end!=end.normalize() or start>=end:raise ValueError('Require local midnight dates')
    return pd.date_range(start.tz_localize(TZ),end.tz_localize(TZ),freq='h',inclusive='left').tz_convert('UTC')


def period_capacity(store,cutoff,start,end):
    expected=hours(start,end);cutoff=utc(cutoff)
    if cutoff>=expected[0]:raise ValueError('Cannot use a partly elapsed period as future scenario')
    valid=[r for t in expected if (r:=store.choose(cutoff,t)) is not None]
    result={'hours_expected':len(expected),'hours_known':len(valid),'coverage':len(valid)/len(expected),'receipts':sorted({(r['horizon'],r['receipt_sha256'],r['received']) for r in valid})}
    if len(valid)!=len(expected):return {**result,'status':'missing_or_partial','features':None}
    a=pd.DataFrame(valid);f={k:float(a[k].mean()) for k in FEATURES if k not in ('import_min_mw','week_fraction')}
    f['import_min_mw']=float(a.import_min_mw.min());f['week_fraction']=float((a.horizon=='week').mean())
    return {**result,'status':'complete','features':f}


def validate(s):
    if s['version']!=VERSION:raise ValueError('Wrong archive schema')
    origin=pd.Timestamp(s['origin']);cut=utc(s['cutoff']);gen=utc(s['generated_at'])
    if gen<cut or cut.tz_convert(TZ).tz_localize(None).normalize()!=origin or gen.tz_convert(TZ).tz_localize(None).normalize()!=origin:raise ValueError('Invalid actual generation time')
    if pd.Timestamp(s['price_data_through'])>=origin:raise ValueError('Future training label')
    expected_dates=[str((origin+pd.Timedelta(days=i)).date()) for i in range(6,15)]
    if [r['date'] for r in s['days']]!=expected_dates:raise ValueError('Incomplete daily forecast grid')
    expected_months=[(origin.replace(day=1)+pd.DateOffset(months=i)).strftime('%Y-%m') for i in range(1,7)]
    if [r['month'] for r in s['months']]!=expected_months:raise ValueError('Incomplete monthly forecast grid')
    for r in s['days']+s['months']:
        start=pd.Timestamp(r.get('date',r.get('month')));end=start+(pd.Timedelta(days=1) if 'date'in r else pd.DateOffset(months=1));n=len(hours(start,end))
        if gen>=hours(start,end)[0] or not np.isfinite([r['price'],r['lower'],r['upper']]).all() or r['lower']>r['upper']:raise ValueError('Invalid baseline')
        c=r['nucs'];known=c['hours_known']
        if n!=c['hours_expected'] or not 0<=known<=n or not np.isclose(c['coverage'],known/n):raise ValueError('Invalid capacity coverage')
        if any(utc(x[2])>cut for x in c['receipts']):raise ValueError('Receipt after forecast cutoff')
        if (known==n)!=(c['status']=='complete') or (known==n)!=(c['features'] is not None):raise ValueError('Inconsistent capacity status')
        if c['features'] is not None and (set(c['features'])!=set(FEATURES) or not np.isfinite(list(c['features'].values())).all()):raise ValueError('Invalid capacity features')
    return gen


def capture(root=SNAPS,receipt_root=PRIVATE):
    started=pd.Timestamp.now(tz='UTC');origin=started.tz_convert(TZ).tz_localize(None).normalize();root=Path(root);dest=root/f'{origin.date()}.json'
    if dest.exists():raise FileExistsError('Immutable private daily snapshot exists; never backdate or overwrite')
    raw=load_prices('history/prices.csv',started,refresh=True);d=local_daily(raw,started.floor('h'))
    last=d.loc[:origin-pd.Timedelta(days=1)].last_valid_index()
    if last!=origin-pd.Timedelta(days=1):raise ValueError('Missing prior completed daily price')
    days,di=daily_outlook(d,origin);months,mi=monthly_outlook(d,origin)
    store=Receipts(receipt_root)
    for r in days:
        a=pd.Timestamp(r['date']);r['nucs']=period_capacity(store,started,a,a+pd.Timedelta(days=1))
    for r in months:
        a=pd.Timestamp(r['month']);r['nucs']=period_capacity(store,started,a,a+pd.DateOffset(months=1))
    generated=pd.Timestamp.now(tz='UTC')
    s={'version':VERSION,'origin':str(origin.date()),'cutoff':started.isoformat(),'generated_at':generated.isoformat(),'price_data_through':str(last.date()),
       'daily_baseline_method':di['method'],'monthly_baseline_method':mi['method'],'unit':'snt/kWh incl VAT','days':days,'months':months,
       'note':'Baseline only; no NUCS-informed price model fitted. Capacity is an indicative scenario and missing forecasts remain missing.'}
    validate(s);root.mkdir(parents=True,exist_ok=True)
    with dest.open('x') as f:json.dump(s,f,indent=2,allow_nan=False);f.write('\n')
    return s


def review(daily,now,root=SNAPS):
    now=utc(now);monthly=complete_months(daily);all_rows={'days':[],'months':[]};paths=sorted(Path(root).glob('????-??-??.json'))
    for p in paths:
        s=json.loads(p.read_text());gen=validate(s)
        if gen>now or p.stem!=s['origin']:raise ValueError('Invalid archived snapshot')
        for typ in all_rows:
            for r in s[typ]:
                k=pd.Timestamp(r.get('date',r.get('month')));end=k+(pd.Timedelta(days=1) if typ=='days' else pd.DateOffset(months=1))
                # Wait until local period has ended and the actual is complete.
                a=(daily if typ=='days' else monthly).get(k,np.nan)
                settled=end.tz_localize(TZ).tz_convert('UTC')<=now and np.isfinite(a)
                all_rows[typ].append({'origin':s['origin'],'target':k,'baseline':r['price'],'capacity':r['nucs'],'actual':float(a*VAT) if settled else None})
    out={'version':VERSION,'status':'collecting','updated_at':now.isoformat(),'snapshots':len(paths),'periods':{}}
    for typ,rows in all_rows.items():
        known=[x for x in rows if x['capacity']['status']=='complete'];paired=[x for x in known if x['actual'] is not None]
        # Do not inflate independent evidence by counting repeated leads or
        # repeated daily collections of the same official release as new periods.
        targets={x['target'] for x in paired};weeks={x.to_period('W-SUN') for x in targets}
        hashes={r[1] for x in paired for r in x['capacity']['receipts']}
        settled=[x for x in rows if x['actual'] is not None]
        ready=(len(targets)>=90 and len(weeks)>=12 and len(hashes)>=12) if typ=='days' else (len(targets)>=12 and len(hashes)>=12)
        out['periods'][typ]={'baseline_pairs':len(rows),'complete_capacity_pairs':len(known),'settled_baseline_pairs':len(settled),'settled_capacity_pairs':len(paired),
            'distinct_settled_targets_with_capacity':len(targets),'distinct_settled_delivery_weeks':len(weeks),'distinct_receipt_payloads':len(hashes),
            'matched_baseline_mae':float(np.mean([abs(x['baseline']-x['actual']) for x in paired])) if paired else None,'training_review_ready':ready}
    if any(v['training_review_ready'] for v in out['periods'].values()):out['status']='review_sample_available_not_promoted'
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--review-only',action='store_true');a=p.parse_args()
    if not a.review_only:
        s=capture();print('Private baseline archived',s['generated_at'],'complete NUCS day/month pairs',sum(r['nucs']['status']=='complete' for r in s['days']),sum(r['nucs']['status']=='complete' for r in s['months']),flush=True)
    now=pd.Timestamp.now(tz='UTC');d=local_daily(load_prices('history/prices.csv',now,refresh=True),now.floor('h'));r=review(d,now);save(REPORT,r);print('Private review coverage',r['periods'],flush=True)
