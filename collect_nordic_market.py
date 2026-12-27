"""Private Nordic market research collection. NVE data NLOD; Energiföretagen
and Nord Pool raw data not for redistribution without confirmed rights.
"""
import argparse,json,re,time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urljoin
from html.parser import HTMLParser
import pandas as pd
from collect_umm_research import fetch,fmt

PRIVATE=Path("experiments/nordic_private")
NVE="https://biapi.nve.no/magasinstatistikk/api/Magasinstatistikk/HentOffentligData"
SE_ANNUAL="https://www.energiforetagen.se/statistik/elstatistik/arkiv-aldre-statistik/"
SE_ARCHIVE="https://www.energiforetagen.se/statistik/kraftlaget/kraftlagets-arkiv/"
SE_AREAS=["10Y1001A1001A44P","10Y1001A1001A45N","10Y1001A1001A46L","10Y1001A1001A47J"]

def get(url,path=None):
    if path and path.exists():return path.read_bytes()
    with urlopen(Request(url,headers={"User-Agent":"Sahkoennuste research/1.0"}),timeout=60) as r:b=r.read()
    if path:
        tmp=path.with_suffix(".tmp");tmp.write_bytes(b);tmp.replace(path)
    return b

class Links(HTMLParser):
    def __init__(self):super().__init__();self.a=None;self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":self.a=[dict(attrs).get("href",""),""]
    def handle_data(self,d):
        if self.a:self.a[1]+=d
    def handle_endtag(self,tag):
        if tag=="a" and self.a:
            h,t=self.a;self.a=None;self.links.append((t.strip(),h))

def links(url):
    p=Links();p.feed(get(url).decode());return [(t,urljoin(url,h)) for t,h in p.links]

def collect_se(root):
    for text,url in links(SE_ANNUAL):
        m=re.search(r"Veckostatistik för (202[0-5])",text)
        if m:
            year=int(m.group(1))
            if year<2023:continue
            get(url,root/f"se_weekly_{year}.xlsx");print("Sweden annual",year,flush=True);time.sleep(1)
    for text,url in links(SE_ARCHIVE):
        m=re.match(r"Vecka\s+(\d+)",text)
        if m and ".pdf" in url.lower() and "2026" in url:
            week=int(m.group(1))
            try:
                get(url,root/f"se_week_2026_{week:02d}.pdf");print("Sweden 2026 week",week,flush=True)
            except Exception as e:print("Missing Swedish report",week,str(e),flush=True)
            time.sleep(1.2)

def collect_nuclear(root,start,end):
    start=pd.Timestamp(start);end=pd.Timestamp(end)
    windows=[start]+[x for x in pd.date_range(start.normalize()+pd.offsets.YearBegin(),end,freq="YS",tz="UTC") if start<x<end]+[end]
    all_records={}
    for a,b in zip(windows[:-1],windows[1:]):
        p=root/f"se-nuclear-{a.strftime('%Y%m%d')}-{b.strftime('%Y%m%d')}.json"
        if p.exists():records=json.loads(p.read_text())
        else:
            records=[];total=None;skip=0
            while True:
                x=fetch({"Areas":SE_AREAS,"FuelTypes":14,"PublicationStartDate":fmt(a),"PublicationStopDate":fmt(b),
                         "IncludeOutdated":"true","Limit":500,"Skip":skip})
                if total is None:total=x["total"]
                if x["total"]!=total:raise ValueError("Changing UMM total")
                if not x["items"] and skip<total:raise ValueError("Truncated page")
                records+=x["items"];skip+=len(x["items"])
                if skip>=total:break
                time.sleep(1.5)
            if len(records)!=total or len({(m["messageId"],m["version"]) for m in records})!=total:raise ValueError("Duplicate or missing page")
            p.write_text(json.dumps(records,ensure_ascii=False),encoding="utf-8")
            time.sleep(1.5)
        for m in records:
            if a<=pd.Timestamp(m["publicationDate"])<b:
                all_records[(m["messageId"],m["version"])]=m
        print("Swedish nuclear",a.date(),b.date(),len(records),flush=True)
    records=sorted(all_records.values(),key=lambda m:(pd.Timestamp(m["publicationDate"]),m["version"]))
    with (root/"se_nuclear_revisions.jsonl").open("w") as f:
        for m in records:f.write(json.dumps(m,ensure_ascii=False)+"\n")
    print("Swedish nuclear revisions",len(records),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--end",required=True);p.add_argument("--only",choices=["se","nuclear","all"],default="all");a=p.parse_args()
    PRIVATE.mkdir(parents=True,exist_ok=True)
    if a.only in ("nuclear","all"):collect_nuclear(PRIVATE,"2021-01-01T00:00:00Z",a.end)
    if a.only in ("se","all"):collect_se(PRIVATE)
    if a.only=="all":get(NVE,PRIVATE/"nve_reservoir.json")
