"""Score true recorded Fingrid wind forecast snapshots, without new API calls.
One latest whole snapshot per UTC day at/before 08 UTC; only complete, eligible
future hourly forecasts and settled measured production. Aggregate report only.
"""
import argparse,json,re
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
TZ='Europe/Helsinki'
SNAPSHOTS=Path('history/wind_forecast_snapshots')
RESULT=Path('evaluation/fingrid_wind_forecast_skill.json')
PATTERN=re.compile(r'^\d{8}T\d{12}Z\.csv$')


def hourly_actual(path):
    d=pd.read_csv(path,usecols=['startTime','endTime','value'])
    a=pd.to_datetime(d.startTime,utc=True,format='mixed');b=pd.to_datetime(d.endTime,utc=True,format='mixed')
    durations=((b-a)/pd.Timedelta(minutes=15)).to_numpy();v=pd.to_numeric(d.value,errors='coerce').to_numpy(float)
    if not np.isin(durations,[1,2,4]).all():raise ValueError('Invalid observed interval duration')
    good=(a==a.dt.floor('15min')).to_numpy();a=a[good];n=durations[good].astype(int);v=v[good]
    starts=np.repeat(a.array.asi8,n)+np.concatenate([np.arange(i)*900_000_000_000 for i in n])
    s=pd.Series(np.repeat(v,n),index=pd.to_datetime(starts,utc=True)).sort_index();s=s[~s.index.duplicated(keep=False)]
    s=s.where(np.isfinite(s)&(s>=0));h=s.resample('h').agg(['mean','count'])
    return h['mean'].where(h['count']==4)


def candidates(root,now,days=120):
    selected={};first=now.normalize()-pd.Timedelta(days=days)
    for p in Path(root).glob('*.csv'):
        if not PATTERN.match(p.name):continue
        ts=pd.Timestamp(datetime.strptime(p.stem,'%Y%m%dT%H%M%S%fZ'),tz='UTC')
        day=ts.normalize();cutoff=day+pd.Timedelta(hours=8)
        if ts>now or cutoff>now or day<first or ts>cutoff:continue
        if day not in selected or selected[day][0]<ts:selected[day]=(ts,p)
    return selected


def forecast_hours(path,receipt,origin):
    d=pd.read_csv(path,usecols=['retrieved_at','target','wind_mw'])
    t=pd.to_datetime(d.target,utc=True,format='mixed');r=pd.to_datetime(d.retrieved_at,utc=True,format='mixed');v=pd.to_numeric(d.wind_mw,errors='coerce')
    if r.nunique()!=1 or r.iloc[0]!=receipt or t.duplicated().any() or not np.isfinite(v).all() or (v<0).any():raise ValueError(f'Invalid snapshot {path.name}')
    s=pd.Series(v.to_numpy(),index=pd.DatetimeIndex(t));s=s[(s.index>=receipt)&(s.index==s.index.floor('15min'))]
    h=s.resample('h').agg(['mean','count']);h=h[h['count']==4]['mean']
    date=h.index.tz_convert(TZ).tz_localize(None).normalize();lead=(date-origin.tz_localize(None)).days
    return pd.DataFrame({'target':h.index,'origin':origin,'date':date,'lead':lead,'forecast':h.to_numpy()}).query('1 <= lead <= 3')


def metrics(rows):
    if rows.empty:return {'n':0,'origins':0,'target_days':0,'mae_mw':None,'rmse_mw':None,'bias_mw':None,'low_wind_pairs':0,'low_wind_mae_mw':None,'low_wind_bias_mw':None,'low_wind_days':0}
    err=rows.forecast-rows.actual;low=rows.actual<=2000
    return {'n':len(rows),'origins':int(rows.origin.nunique()),'target_days':int(rows.date.nunique()),'mae_mw':float(err.abs().mean()),'rmse_mw':float(np.sqrt((err**2).mean())),
        'bias_mw':float(err.mean()),'low_wind_pairs':int(low.sum()),'low_wind_mae_mw':float(err[low].abs().mean()) if low.any() else None,
        'low_wind_bias_mw':float(err[low].mean()) if low.any() else None,'low_wind_days':int(rows.loc[low,'date'].nunique())}


def evaluate(root=SNAPSHOTS,history='history/wind_power.csv',now=None,days=120):
    now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now).tz_convert('UTC')
    selected=candidates(root,now,days);parts=[forecast_hours(p,ts,d) for d,(ts,p) in sorted(selected.items())]
    if parts:rows=pd.concat(parts,ignore_index=True)
    else:rows=pd.DataFrame(columns=['target','origin','date','lead','forecast'])
    actual=hourly_actual(history)
    if not rows.empty:
        # Allow a conservative two-hour interval after the target hour settles.
        rows=rows[rows.target+pd.Timedelta(hours=3)<=now].copy();rows['actual']=actual.reindex(rows.target).to_numpy();rows=rows.dropna(subset=['actual'])
    else:rows['actual']=pd.Series(dtype=float)
    by={str(i):metrics(rows[rows.lead==i]) for i in (1,2,3)};allm=metrics(rows)
    adequate=allm['origins']>=30 and allm['target_days']>=30 and allm['low_wind_days']>=10 and min(by[str(i)]['origins'] for i in (1,2))>=25
    return {'updated':now.isoformat(),'status':'review_sample_available' if adequate else 'collecting','definition':'Latest genuinely recorded snapshot by 08 UTC, next 1–3 Finnish calendar days; complete four quarter-hour wind MW values per hour. Low wind = observed <=2000 MW. No future measurements used as predictors.',
        'window_days':days,'selected_issue_days':len(selected),'all':allm,'by_lead':by,'note':'One physical hour can occur at multiple leads. Day 3 uses partial coverage because source horizon is 72h. Measured history may be subsequently corrected. No automatic promotion or alarms.'}


def run(root=SNAPSHOTS,history='history/wind_power.csv',output=RESULT,now=None):
    report=evaluate(root,history,now);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(output);print('Wind forecast evaluation',report['status'],report['all'],flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(SNAPSHOTS));p.add_argument('--history',default='history/wind_power.csv');p.add_argument('--output',default=str(RESULT));p.add_argument('--now');a=p.parse_args();run(a.root,a.history,a.output,a.now)
