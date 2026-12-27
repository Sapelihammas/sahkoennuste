from pathlib import Path
import numpy as np, pandas as pd, json
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
root=Path("experiments/artifacts")
folders=[root/"regional/wind_regional",root/"capacity/models/wind_capacity",root/"spatial/models/wind_spatial"]
def metrics(a,p):
 e=np.asarray(p)-np.asarray(a)
 return (np.abs(e).mean(),np.sqrt(np.mean(e**2)),e.mean())
report=[]
for day in range(1,6):
 price=pd.read_csv(root/"challenger"/f"test_predictions_v2_day{day}.csv",parse_dates=["timestamp"]).set_index("timestamp")
 p=[pd.read_csv(x/f"test_day{day}.csv",parse_dates=["timestamp"]).set_index("timestamp").predicted_mw.rename(f"wind{i}") for i,x in enumerate(folders)]
 d=price.join(p,how="inner").dropna()
 d["wind_h"]=(.25*d.wind0+.25*d.wind1+.5*d.wind2)/1000
 z=d.index.tz_convert("Europe/Helsinki")
 d["hour_sin"]=np.sin(2*np.pi*z.hour/24);d["hour_cos"]=np.cos(2*np.pi*z.hour/24)
 d["price_x_wind"]=d.predicted*d.wind_h
 d["error"]=d.actual-d.predicted
 # disjoint time segments; gap of 6 days for market information availability
 end=d.index.max();test_start=end-pd.Timedelta(days=29);val_start=test_start-pd.Timedelta(days=26)
 train=d[d.index<val_start-pd.Timedelta(days=6)]
 val=d[(d.index>=val_start)&(d.index<test_start-pd.Timedelta(days=6))]
 test=d[d.index>=test_start]
 train2=d[d.index<test_start-pd.Timedelta(days=6)]
 options={"unchanged":None,"bias":[],"wind":["wind_h"],"wind_price":["wind_h","predicted"],"wind_price_hour":["wind_h","predicted","hour_sin","hour_cos"]}
 def predict(kind,train,target):
  cols=options[kind]
  if kind=="unchanged":return target.predicted
  if kind=="bias":return target.predicted+train.error.median()
  model=make_pipeline(StandardScaler(),Ridge(alpha=150))
  model.fit(train[cols],train.error)
  return target.predicted+model.predict(target[cols])
 scored={k:metrics(val.actual,predict(k,train,val)) for k in options}
 selected=min(scored,key=lambda k:scored[k][0])
 final=metrics(test.actual,predict(selected,train2,test))
 base=metrics(test.actual,test.predicted)
 print(day,len(d),len(train),len(val),len(test),selected, "val", {k:round(v[0],3) for k,v in scored.items()}, "baseline",np.round(base,3), "candidate",np.round(final,3), "MAE change",round((1-final[0]/base[0])*100,1), flush=True)

 Path("evaluation").mkdir(exist_ok=True)
 report.append({"day":day,"selection":selected,"n_test":len(test),
  "base_mae_snt_kwh_incl_vat":round(float(base[0]*1.255),3),
  "candidate_mae_snt_kwh_incl_vat":round(float(final[0]*1.255),3),
  "base_rmse_snt_kwh_incl_vat":round(float(base[1]*1.255),3),
  "candidate_rmse_snt_kwh_incl_vat":round(float(final[1]*1.255),3),
  "mae_change_pct":round(float((1-final[0]/base[0])*100),2),
  "accepted":bool(final[0]<base[0] and final[1]<=base[1])})
Path("evaluation/h_price_correction.json").write_text(json.dumps({
 "method":"time-separated residual calibration using archived out-of-sample H wind ensemble and V2 price predictions",
 "test_note":"Final 30 days of overlapping Sep–Nov 2026 target records; 6-day embargo; this is a residual correction experiment, not full H feature retraining.",
 "artifact_ids":{"challenger_v2":16639953334,"regional_wind":17258966621,"capacity":17262383052,"spatial":17267690452},
 "results":report},indent=2))
