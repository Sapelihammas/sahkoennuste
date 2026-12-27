"""Exploratory additional grid-context features for the short GFS challenger.
Uses only completed local days, with interval-duration-weighted quantities.
This experiment follows the first historical challenger; not independent live evidence.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from train_weather_challenger import (load_weather,load_prices,prior_prices,frames,
    evaluate_and_fit,HOURLY_FEATURES,CONTEXT,CALENDAR,HOUR,TZ,improvement_gate)

def daily_grid(path):
    d=pd.read_csv(path)
    d["t"]=pd.to_datetime(d.startTime,utc=True,format="mixed")
    d["end"]=pd.to_datetime(d.endTime,utc=True,format="mixed")
    d=d.drop_duplicates("t",keep="last").sort_values("t")
    minutes=(d.end-d.t).dt.total_seconds()/60
    d["minutes"]=minutes;d["weighted"]=pd.to_numeric(d.value,errors="coerce")*minutes
    d["day"]=d.t.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    s=d.groupby("day")[["weighted","minutes"]].sum()
    local=s.index.tz_localize(TZ)
    expected=(local+pd.DateOffset(days=1)-local).total_seconds()/60
    return (s.weighted/s.minutes).where(s.minutes==expected).asfreq("D")

def grid_context():
    consumption=daily_grid("history/consumption.csv")
    wind=daily_grid("history/wind_power.csv")
    data=pd.DataFrame({"consumption":consumption,"windgen":wind,"residual":consumption-wind}).asfreq("D")
    data=data.reindex(pd.date_range(data.index.min(),data.index.max()+pd.Timedelta(days=1),freq="D"))
    out=pd.DataFrame(index=data.index)
    for c in data:
        for n in (1,3,7,30):
            out[c+str(n)]=data[c].shift(1).rolling(n,min_periods=max(1,int(n*.8))).mean()
    out["wind_high90"]=data.windgen.shift(1).rolling(90,min_periods=70).quantile(.9)
    out.index.name="origin"
    return out.reset_index()

if __name__=="__main__":
    now=pd.Timestamp.now(tz="UTC")
    issue=now.tz_convert(TZ).tz_localize(None).normalize()
    raw=load_prices("history/prices.csv",now,True);actual,daily=prior_prices(raw,now)
    hourly,_=frames(load_weather(),actual,daily)
    grid=grid_context();columns=[c for c in grid if c!="origin"]
    hourly=hourly.merge(grid,on="origin",how="left",validate="many_to_one")
    model,test,report=evaluate_and_fit(hourly,HOURLY_FEATURES+columns,CONTEXT+CALENDAR+HOUR+columns,issue,True)
    report["note"]="Exploratory follow-up after the initial historical weather test. Uses only completed calendar days of measured wind generation and consumption; high wind quantile is not installed capacity. Not live validation."
    Path("evaluation/grid_weather_experiment.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
