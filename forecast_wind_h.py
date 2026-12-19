from pathlib import Path
import time, requests, joblib
import pandas as pd
import numpy as np
from collect_regional_weather import POINTS, VARIABLES
origin=pd.Timestamp.now(tz="UTC")
frames=[]
for name,lat,lon in POINTS:
    for attempt in range(5):
        print(f'Fetching {name}, attempt {attempt+1}',flush=True)
        try:
            r=requests.get("https://api.open-meteo.com/v1/forecast",params=dict(latitude=lat,longitude=lon,hourly=",".join(VARIABLES),models="gfs_global",timezone="GMT",wind_speed_unit="ms",forecast_days=7),timeout=(45,90))
            r.raise_for_status()
            df=pd.DataFrame(r.json()["hourly"])
            assert df[VARIABLES].notna().all().all()
            break
        except (requests.RequestException,AssertionError) as exc:
            print(f'{name}: {exc}',flush=True)
            if attempt==4: raise
            time.sleep(min(60,10*2**attempt))
    df["city"]=name
    frames.append(df)
    time.sleep(1)
w=pd.concat(frames)
w["timestamp"]=pd.to_datetime(w.time,utc=True)
w=w.pivot(index="timestamp",columns="city",values=VARIABLES)
w.columns=[f"{v}_forecast_{c}" for v,c in w.columns]
weights=pd.read_csv("wind_join/annual_spatial_weights.csv").pivot(index="year",columns="city",values="share").fillna(0)
cap=pd.read_csv("history/wind_capacity.csv")
cap["timestamp"]=pd.to_datetime(cap.timestamp,utc=True)
available=cap.loc[cap.timestamp<=origin-pd.Timedelta(days=14)].sort_values("timestamp").iloc[-1]
assert origin-available.timestamp<pd.Timedelta(days=30),"Capacity archive stale"
start=origin.ceil("h")
rows=[]
for d in range(1,6):
    idx=pd.date_range(start+pd.Timedelta(days=d-1),periods=24,freq="h")
    X=w.reindex(idx).copy()
    speed=X[[c for c in X if c.startswith("wind_speed_100m_")]]
    X["wind_proxy_mean"]=speed.clip(0,12).pow(3).mean(axis=1)
    X["wind_speed_mean"]=speed.mean(axis=1)
    X["wind_speed_std"]=speed.std(axis=1)
    X["month_sin"]=np.sin(2*np.pi*idx.month/12)
    X["month_cos"]=np.cos(2*np.pi*idx.month/12)
    X["trend_days"]=(idx-pd.Timestamp("2023-01-01",tz="UTC")).total_seconds()/86400
    names=[c.removeprefix("wind_speed_100m_forecast_") for c in speed]
    weight=weights.reindex(index=[origin.year],columns=names).fillna(0).to_numpy()[0]
    assert np.isclose(weight.sum(),1)
    v=speed.to_numpy()
    X["weighted_cubic"]=np.sum(weight*np.clip(v,0,12)**3,axis=1)
    X["weighted_speed"]=np.sum(weight*v,axis=1)
    X["weighted_spread"]=np.sqrt(np.sum(weight*(v-X.weighted_speed.to_numpy()[:,None])**2,axis=1))
    preds=[]
    for folder in ["wind_regional","wind_capacity","wind_spatial"]:
        path=Path("models")/folder
        b=joblib.load(path/f"day{d}.joblib")
        features=X[b["features"]]
        assert features.notna().all().all()
        p=np.maximum(0,b["model"].predict(features))
        if folder!="wind_regional": p*=available.capacity_mw
        # Initial calibration from historical holdout only; replace with live errors when available.
        t=pd.read_csv(path/f"test_day{d}.csv",index_col=0)
        t.index=pd.to_datetime(t.index,utc=True)
        t=t.sort_index()
        t=t.loc[t.index<=origin-pd.Timedelta(days=6)]
        t=t.loc[t.index>=t.index.max()-pd.Timedelta(days=30)]
        assert len(t)>=168
        offset=(t.actual_mw-t.predicted_mw).mean()
        preds.append(np.maximum(0,p+offset))
    h=.25*preds[0]+.25*preds[1]+.5*preds[2]
    for i,ts in enumerate(idx):
        rows.append(dict(retrieved_at=origin.isoformat(),target=ts.isoformat(),lead_day=d,wind_mw=h[i],regional_corrected_mw=preds[0][i],capacity_corrected_mw=preds[1][i],spatial_corrected_mw=preds[2][i],capacity_mw=available.capacity_mw,calibration="historical_initial"))
result=pd.DataFrame(rows)
assert len(result)==120 and np.isfinite(result.wind_mw).all()
out=Path("wind_h_forecasts");out.mkdir(exist_ok=True)
result.to_csv(out/(origin.strftime("%Y%m%dT%H%M%S%fZ")+".csv"),index=False)
print("Saved",len(result),"experimental H forecasts")
