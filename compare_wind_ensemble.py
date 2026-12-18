from pathlib import Path
import pandas as pd
import numpy as np
rows=[]
for d in range(1,6):
    def load(folder):
        x=pd.read_csv(Path("models")/folder/f"test_day{d}.csv",index_col=0)
        x.index=pd.to_datetime(x.index,utc=True)
        return x.sort_index()
    a,b=load("wind_regional").align(load("wind_capacity"),join="inner",axis=0)
    assert np.allclose(a.actual_mw,b.actual_mw)
    cutoff=a.index.min()+pd.Timedelta(days=45)
    calibrated={}
    for raw,cal,x in [("A","B",a),("C","D",b)]:
        offset=(x.actual_mw-x.predicted_mw).rolling("30D",min_periods=168).mean()
        offset.index+=pd.Timedelta(days=6)
        offset=offset.reindex(x.index,method="ffill")
        mask=x.index>=cutoff
        assert offset.loc[mask].notna().all()
        calibrated[cal]=(x.predicted_mw+offset).clip(lower=0)
        for name,p in [(raw,x.predicted_mw),(cal,(x.predicted_mw+offset).clip(lower=0))]:
            e=(p-x.actual_mw).loc[mask]
            rows.append(dict(day=d,model=name,n=len(e),mae=e.abs().mean(),bias=e.mean(),rmse=np.sqrt((e**2).mean()),wape=e.abs().sum()/x.actual_mw.loc[mask].abs().sum()))
    # Fixed equal weights, no fitting on evaluation outcomes.
    p=(calibrated["B"]+calibrated["D"])/2
    e=(p-a.actual_mw).loc[mask]
    rows.append(dict(day=d,model="BD50",n=len(e),mae=e.abs().mean(),bias=e.mean(),rmse=np.sqrt((e**2).mean()),wape=e.abs().sum()/a.actual_mw.loc[mask].abs().sum()))
r=pd.DataFrame(rows)
print(r.to_string(index=False))
print(r.groupby("model")[["mae","bias","rmse","wape"]].mean().to_string())
r.to_csv("wind_four_model_metrics.csv",index=False)
