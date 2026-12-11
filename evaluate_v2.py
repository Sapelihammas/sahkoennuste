"""Archive immutable forecasts and evaluate elapsed hours."""
import json
from pathlib import Path
import pandas as pd

def main():
    root=Path("evaluation")
    archive=root/"forecasts"
    archive.mkdir(parents=True,exist_ok=True)
    data=json.loads(Path("docs/data_v2_test.json").read_text())
    stamp=pd.Timestamp(data["updated"]).strftime("%Y%m%dT%H%M%S%fZ")
    path=archive/(stamp+".json")
    if not path.exists():
        path.write_text(json.dumps(data))
    actual=pd.read_csv("history/prices.csv")
    actual["startTime"]=pd.to_datetime(actual["startTime"],utc=True,format="mixed")
    actual=actual.drop_duplicates("startTime").set_index("startTime").sort_index()
    grouped=actual["price_excl_vat"].resample("1h")
    actual=grouped.mean().where(grouped.count()==4).dropna()
    rows=[]
    for p in sorted(archive.glob("*.json")):
        d=json.loads(p.read_text())
        for row in d["forecast"]:
            t=pd.Timestamp(row["start"])
            if t+pd.Timedelta(hours=1)>pd.Timestamp.now(tz="UTC") or t not in actual.index:
                continue
            rows.append({"issued":d["updated"],"target":t,"day":row["model_day"],"prediction":row["price_excl_vat"],"actual":actual.loc[t]})
    df=pd.DataFrame(rows)
    report={"updated":data["updated"],"archived_runs":len(list(archive.glob("*.json"))),"evaluated_predictions":len(df),"windows":{}}
    if not df.empty:
        df["error"]=df["prediction"]-df["actual"]
        df["absolute_error"]=df["error"].abs()
        for days in (7,30,90):
            subset=df[df["target"]>=pd.Timestamp.now(tz="UTC")-pd.Timedelta(days=days)]
            report["windows"][str(days)]={str(day):{"count":len(g),"mae":round(float(g.absolute_error.mean()),3),"bias":round(float(g.error.mean()),3)} for day,g in subset.groupby("day")}
    (root/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
