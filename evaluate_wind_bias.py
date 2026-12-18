from pathlib import Path
import numpy as np
import pandas as pd
out=Path("models/wind_regional")
rows=[]
for day in range(1,6):
    df=pd.read_csv(out/f"test_day{day}.csv",index_col=0)
    df.index=pd.to_datetime(df.index,utc=True)
    df=df.sort_index()
    error=df.actual_mw-df.predicted_mw
    # Only use realized errors at least six days old.
    lag=error.rolling("30D",min_periods=168).mean()
    lag.index=lag.index+pd.Timedelta(days=6)
    offset=lag.reindex(df.index,method="ffill")
    cutoff=df.index.min()+pd.Timedelta(days=45)
    test=df.loc[df.index>=cutoff].copy()
    offset=offset.reindex(test.index)
    assert offset.notna().all()
    for name,p in {"raw":test.predicted_mw,"rolling_bias":(test.predicted_mw+offset).clip(lower=0)}.items():
        e=p-test.actual_mw
        rows.append(dict(day=day,method=name,n=len(e),mae=e.abs().mean(),bias=e.mean(),rmse=np.sqrt((e**2).mean()),wape=e.abs().sum()/test.actual_mw.abs().sum()))
    print("Day",day,"monthly bias",(-error).resample("MS").mean().to_dict())
summary=pd.DataFrame(rows)
summary.to_csv(out/"bias_calibration.csv",index=False)
print(summary.to_string(index=False))
