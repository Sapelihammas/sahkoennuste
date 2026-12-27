"""Exploratory adaptive bias calibration of archived V2 out-of-sample forecasts.
Each issue may only see errors on fully settled prior Finnish calendar days.
Select calibration from early dates, test later.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

TZ="Europe/Helsinki";VAT=1.255
START=pd.Timestamp("2026-09-20")
TEST=pd.Timestamp("2026-10-18")
END=pd.Timestamp("2026-12-03")
rows=[]
for lead in range(1,6):
    d=pd.read_csv(f"models/test_predictions_v2_day{lead}.csv")
    d["target"]=pd.to_datetime(d.timestamp,utc=True)
    loc=d.target.dt.tz_convert(TZ)
    d["date"]=loc.dt.tz_localize(None).dt.normalize()
    d["hour"]=loc.dt.hour;d["lead"]=lead
    d["origin"]=d.date-pd.Timedelta(days=lead)
    d["actual"]*=VAT;d["predicted"]*=VAT
    d["error"]=d.actual-d.predicted
    rows.append(d)
x=pd.concat(rows,ignore_index=True)
# Use earlier errors for calibration, only origins at least two weeks after
# first archived predictions for method selection.
sel=x[(x.origin>=START)&(x.date<TEST)].copy()
test=x[(x.origin>=TEST)&(x.date<=END)].copy()
def score(d,p):
    e=d.actual.to_numpy()-np.asarray(p)
    return {"mae":round(float(np.abs(e).mean()),4),"rmse":round(float(np.sqrt(np.mean(e**2))),4),"bias":round(float(-e.mean()),4),"n":len(e)}
def predict(d,window,stat,group,shrink):
    out=[]
    for issue,g in d.groupby("origin",sort=False):
        prior=x[(x.date<issue)&(x.date>=issue-pd.Timedelta(days=window))]
        if group=="pooled": shift=prior.error.agg(stat) if len(prior)>100 else 0
        elif group=="lead":shift=g.lead.map(prior.groupby("lead").error.agg(stat)).fillna(0).to_numpy()
        else:
            m=prior.groupby(["lead","hour"]).error.agg(stat)
            ix=pd.MultiIndex.from_frame(g[["lead","hour"]])
            shift=m.reindex(ix).fillna(0).to_numpy()
        out.append(pd.Series(g.predicted.to_numpy()+shrink*shift,index=g.index))
    return pd.concat(out).reindex(d.index)
base=score(sel,sel.predicted)
opts=[]
for window in (7,14,30):
    for stat in ("mean","median"):
        for group in ("pooled","lead","lead_hour"):
            for shrink in (.5,1.):
                m=score(sel,predict(sel,window,stat,group,shrink))
                opts.append((m["mae"],m["rmse"],window,stat,group,shrink,m))
valid=[o for o in opts if o[0]<=.98*base["mae"] and o[1]<=base["rmse"]]
selected=min(valid) if valid else None
base_test=score(test,test.predicted)
if selected:
    _,_,window,stat,group,shrink,m=selected
    candidate=score(test,predict(test,window,stat,group,shrink))
    report={"selection":{"window":window,"stat":stat,"group":group,"shrink":shrink},"validation_base":base,"validation_candidate":m,"test_base":base_test,"test_candidate":candidate,"test_days":int(test.date.nunique()),"improvement_pct":round(100*(1-candidate["mae"]/base_test["mae"]),2),"passes":candidate["mae"]<=.97*base_test["mae"] and candidate["rmse"]<=base_test["rmse"]}
else:
    report={"selection":None,"validation_base":base,"test_base":base_test,"test_days":int(test.date.nunique()),"passes":False}
report["note"]="Exploratory use of earlier completed target errors only; not live validation. Requires prospective archive and independent confirmation."
print(json.dumps(report,indent=2))
Path("evaluation/v2_online_calibration.json").write_text(json.dumps(report,indent=2)+"\n")
