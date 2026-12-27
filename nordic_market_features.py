"""As-of regional context features for a non-production research model."""
import json,re,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from market_outage_features import parse_revision,load_revisions,features_by_origin,GEN
from collect_nordic_market import SE_AREAS

PRIVATE=Path("experiments/nordic_private")
HYDRO=["no_hydro_anomaly","no_north_hydro_anomaly","se_hydro_fill"]
NUCLEAR=["se_nuclear_out"]

def nve_weekly(path):
    d=pd.read_json(path);d["date"]=pd.to_datetime(d.dato_Id)
    d=d[(d.omrType=="NO")&(d.omrnr==0)|(d.omrType=="EL")&d.omrnr.isin([3,4])].copy()
    if d.duplicated(["omrType","omrnr","date"]).any():raise ValueError("Duplicate NVE date")
    if not d.fyllingsgrad.between(0,1.05).all():raise ValueError("Unphysical reservoir filling")
    if not (d.date.dt.weekday==6).all():raise ValueError("Expected NVE week-end Sunday")
    # Use a fixed climatology that predates all fitting and testing, so anomaly
    # computation does not accidentally incorporate future observations.
    d["group"]=np.where(d.omrType=="NO","no","north")
    d["volume"]=d.fylling_TWh
    g=d.groupby(["date","group"],as_index=False).agg(volume=("volume","sum"),capacity=("kapasitet_TWh","sum"))
    g["fill"]=g.volume/g.capacity;g["week"]=g.date.dt.isocalendar().week.astype(int)
    clim=g[g.date<pd.Timestamp("2021-01-01")].groupby(["group","week"]).fill.mean()
    g["normal"]=[clim.get((a,b),clim.get((a,52))) for a,b in zip(g.group,g.week)]
    g["anomaly"]=g.fill-g.normal
    wide=g.pivot(index="date",columns="group",values="anomaly").rename(columns={"no":HYDRO[0],"north":HYDRO[1]})
    # NVE normally publishes on Wednesday at 13:00; use a full 7-day
    # delay from the reported Sunday, and buffer any later planned releases.
    # Archive does not preserve original revision vintages: research only.
    national=d[d.omrType=="NO"].sort_values("date").set_index("date")
    next_dates=pd.to_datetime(national.neste_Publiseringsdato,format="%Y-%m-%dT%H:%M:%S",errors="coerce")
    planned=next_dates.shift(1).reindex(wide.index)
    known=pd.Series(wide.index+pd.Timedelta(days=7),index=wide.index)
    buffered=planned.dt.normalize()+pd.Timedelta(days=1)
    wide["known_at"]=known.where(buffered.isna()|(known>=buffered),buffered)
    return wide.reset_index()[["date","known_at"]+HYDRO[:2]].sort_values("known_at")

def sweden_weekly(root=PRIVATE):
    root=Path(root);rows=[]
    for p in sorted(root.glob("se_weekly_*.xlsx")):
        if int(p.stem.split("_")[-1])<2023:continue
        d=pd.read_excel(p,header=None)
        date_rows=d.index[d.iloc[:,1].astype(str).str.strip()=="Datum"].tolist()
        fill_rows=d.index[d.iloc[:,0].astype(str).str.strip().str.lower().str.startswith("magasinsfyllnad i %")].tolist()
        if len(date_rows)!=1 or len(fill_rows)!=1:raise ValueError(f"Unknown Swedish weekly sheet layout: {p.name}")
        dates=pd.to_datetime(d.iloc[date_rows[0],2:],errors="coerce")
        fill=pd.to_numeric(d.iloc[fill_rows[0],2:],errors="coerce")
        valid=dates.notna()&fill.notna()
        for date,value in zip(dates[valid],fill[valid]):
            date=pd.Timestamp(date)
            if date.weekday()!=0 or not 0<=value<=100:raise ValueError("Unexpected Swedish observation date/value")
            rows.append((date+pd.Timedelta(days=6),float(value)/100))
    fail=[]
    for p in sorted(root.glob("se_week_2026_*.pdf")):
        week=int(p.stem.split("_")[-1])
        text=subprocess.check_output(["pdftotext","-raw","-f","1","-l","1",str(p),"-"],text=True)
        # Weekly publication explicitly reports fill at the end of the week.
        # Extract the ending value, not last week's value or long-term mean.
        m=re.search(r"veckan\s+från\s+\d+(?:[,.]\d+)?\s*%\s+till\s+(\d+(?:[,.]\d+)?)\s*%",text,re.I)
        # In some shorter reservoir-only reports, the same statement is broken differently.
        if not m:m=re.search(r"till\s+(\d+(?:[,.]\d+)?)\s*%\s*\(vid veckans slut\)",text,re.I)
        if not m:fail.append(week);continue
        value=float(m.group(1).replace(",","."))
        if not 0<=value<=100:raise ValueError("Invalid Swedish fill")
        date=pd.Timestamp.fromisocalendar(2026,week,7)
        # Ensure link and report date agree; no use of a future or wrong week.
        if not re.search(rf"\bVecka\s+0?{week}\b",text,re.I) and not re.search(rf"\b2026-0?{week}\b",text):fail.append(week);continue
        rows.append((date,value/100))
    df=pd.DataFrame(rows,columns=["date",HYDRO[2]]).sort_values("date").drop_duplicates("date",keep="last")
    df["known_at"]=df.date+pd.Timedelta(days=7)
    audit={"swedish_weeks":len(df),"swedish_2026_weeks":int((df.date.dt.year==2026).sum()),"unparsed_2026_weeks":sorted(set(fail))}
    return df,audit

def hydro_context(origins,root=PRIVATE):
    root=Path(root);orig=pd.DataFrame({"origin":pd.to_datetime(sorted(set(origins)))})
    no=nve_weekly(root/"nve_reservoir.json");se,audit=sweden_weekly(root)
    out=orig.copy()
    for data,features in [(no,HYDRO[:2]),(se,HYDRO[2:])]:
        now=pd.merge_asof(orig,data[["known_at"]+features].sort_values("known_at"),left_on="origin",right_on="known_at",direction="backward",tolerance=pd.Timedelta(days=28))
        for f in features:out[f]=now[f].to_numpy()
    audit.update({"norwegian_week_count":len(no),"origin_count":len(out),"missing_by_feature":{f:int(out[f].isna().sum()) for f in HYDRO}})
    return out,audit

def nuclear_context(origins,root=PRIVATE):
    p=Path(root)/"se_nuclear_revisions.jsonl"
    parse=lambda m:parse_revision(m,production_areas=tuple(SE_AREAS+["SE1","SE2","SE3","SE4"]),include_border=False,only_fuel=14)
    revisions,audit=load_revisions(p,parser=parse)
    out=features_by_origin(revisions,origins)[["origin","target","date",GEN[0]]].rename(columns={GEN[0]:NUCLEAR[0]})
    return out,audit
