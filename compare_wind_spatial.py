from pathlib import Path
import pandas as pd
import numpy as np
rows=[]
for d in range(1,6):
    def load(folder):
        x=pd.read_csv(Path("models")/folder/f"test_day{d}.csv",index_col=0)
        x.index=pd.to_datetime(x.index,utc=True)
        return x.sort_index()
    a,b,c=[load(f) for f in ["wind_regional","wind_capacity","wind_spatial"]]
    idx=a.index.intersection(b.index).intersection(c.index)
    a,b,c=[x.loc[idx] for x in [a,b,c]]
    assert np.allclose(a.actual_mw,b.actual_mw) and np.allclose(a.actual_mw,c.actual_mw)
    mask=idx>=idx.min()+pd.Timedelta(days=45)
    def calibrate(x):
        offset=(x.actual_mw-x.predicted_mw).rolling("30D",min_periods=168).mean()
        offset.index+=pd.Timedelta(days=6)
        offset=offset.reindex(idx,method="ffill")
        assert offset.loc[mask].notna().all()
        return (x.predicted_mw+offset).clip(lower=0)
    E=(calibrate(a)+calibrate(b))/2
    F=c.predicted_mw
    G=calibrate(c)
    H=(E+G)/2
    for name,p in [('E',E),('F',F),('G',G),('H',H)]:
        e=(p-a.actual_mw).loc[mask]
        rows.append(dict(day=d,model=name,n=len(e),mae=e.abs().mean(),bias=e.mean(),rmse=np.sqrt((e**2).mean()),wape=e.abs().sum()/a.actual_mw.loc[mask].abs().sum()))
r=pd.DataFrame(rows)
print(r.to_string(index=False))
print(r.groupby("model")[["mae","bias","rmse","wape"]].mean().to_string())
r.to_csv("wind_spatial_metrics.csv",index=False)
