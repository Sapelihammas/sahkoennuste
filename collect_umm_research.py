"""Private, read-only Nord Pool UMM research collector.

Nord Pool permits research/analysis but restricts redistribution. Keep raw
data, intermediate feature tables and message IDs out of the public repo.
Use only published messages, preserve all versions and respect rate limits.
https://www.nordpoolgroup.com/49aff4/globalassets/download-center/remit/remit-umm-services-general-terms-19.11.2024.pdf
"""
import argparse,json,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import pandas as pd

URL="https://ummapi.nordpoolgroup.com/messages"
FI="10YFI-1--------U"
PRIVATE=Path("experiments/market_private")
LIMIT=1000


def fetch(params):
    url=URL+"?"+urlencode(params,doseq=True)
    for attempt in range(3):
        try:
            with urlopen(Request(url,headers={"User-Agent":"Sahkoennuste-research/1.0","Accept":"application/json"}),timeout=45) as r:
                x=json.load(r)
            if not isinstance(x.get("items"),list) or not isinstance(x.get("total"),int):raise ValueError("Invalid response")
            return x
        except Exception as e:
            if attempt==2:raise
            print(f"UMM retry: {type(e).__name__}",flush=True);time.sleep(5*(attempt+1))


def fmt(t):return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect(start,end,output=PRIVATE):
    start=pd.Timestamp(start);end=pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None:raise ValueError("UTC times required")
    start=start.tz_convert("UTC");end=end.tz_convert("UTC")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    dates=[start]+[x for x in pd.date_range(start.normalize()+pd.offsets.QuarterBegin(startingMonth=1),end,freq="QS",tz="UTC") if start<x<end]+[end]
    # Use bounded publication windows rather than enormous offset pagination.
    if len(dates)<2:raise ValueError("Empty window")
    all_records={};window_stats=[]
    for a,b in zip(dates[:-1],dates[1:]):
        name=f"umm-{a.strftime('%Y%m%dT%H%M')}-{b.strftime('%Y%m%dT%H%M')}.json"
        p=output/name
        if p.exists():
            records=json.loads(p.read_text())["items"]
        else:
            records=[];skip=0;total=None
            while True:
                x=fetch({"Areas":FI,"PublicationStartDate":fmt(a),"PublicationStopDate":fmt(b),
                         "IncludeOutdated":"true","Limit":LIMIT,"Skip":skip})
                if total is None:total=x["total"]
                if x["total"]!=total:raise ValueError("Changing total in publication window")
                items=x["items"]
                if not items and skip<total:raise ValueError("Truncated UMM pagination")
                records.extend(items);skip+=len(items)
                print(f"{a.date()}–{b.date()}: {skip}/{total} versions",flush=True)
                if skip>=total:break
                time.sleep(1.3)
            keys={(m["messageId"],m["version"]) for m in records}
            if len(records)!=total or len(keys)!=total:raise ValueError("Duplicate or missing page")
            tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps({"items":records,"total":total},ensure_ascii=False),encoding="utf-8");tmp.replace(p)
            time.sleep(1.3)
        count=0
        for m in records:
            t=pd.Timestamp(m["publicationDate"])
            # Half-open intervals avoid overlap at midnight.
            if t<a or t>=b:continue
            key=(m["messageId"],int(m["version"]))
            if key in all_records and all_records[key]!=m:raise ValueError("Conflicting repeat revision")
            all_records[key]=m;count+=1
        window_stats.append({"start":fmt(a),"end":fmt(b),"versions":count})
    messages=sorted(all_records.values(),key=lambda m:(pd.Timestamp(m["publicationDate"]),m["messageId"],int(m["version"])))
    path=output/"umm_fi_revisions.jsonl"
    with path.open("w",encoding="utf-8") as f:
        for m in messages:f.write(json.dumps(m,ensure_ascii=False)+"\n")
    stats={"start":fmt(start),"end":fmt(end),"versions":len(messages),"threads":len({m["messageId"] for m in messages}),
           "event_statuses":dict(Counter(m["eventStatus"] for m in messages)),"types":dict(Counter(m["messageType"] for m in messages)),
           "window_stats":window_stats,"note":"Raw research data not for redistribution"}
    (output/"coverage.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in stats.items() if k!="window_stats"},ensure_ascii=False),flush=True)
    return path


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",default="2021-01-01T00:00:00Z")
    p.add_argument("--end",default=pd.Timestamp.now(tz="UTC").floor("D").isoformat())
    p.add_argument("--output",default=str(PRIVATE))
    a=p.parse_args();collect(a.start,a.end,a.output)
