import io, pathlib, requests, pandas as pd, numpy as np, geopandas as gpd
from collect_regional_weather import POINTS
def get(url, **params):
    r=requests.get(url,params=params,timeout=120); r.raise_for_status(); j=r.json()
    if 'error' in j: raise RuntimeError(j['error'])
    return j
item=get('https://www.arcgis.com/sharing/rest/content/items/7d18cada2d0f422f933e434f9555670c',f='json')
url=item['url'].rstrip('/')
meta=get(url,f='json')
if 'layers' in meta: url+='/'+str(meta['layers'][0]['id'])
ids=get(url+'/query',f='json',where='1=1',returnIdsOnly='true')['objectIds']
features=[]
for i in range(0,len(ids),200):
    features+=get(url+'/query',f='json',objectIds=','.join(map(str,ids[i:i+200])),outFields='OBJECTID,AGL_M',outSR=4326)['features']
assert len(features)==len(ids)
p=gpd.GeoDataFrame([dict(id=f['attributes']['OBJECTID'],height=f['attributes']['AGL_M'],lon=f['geometry']['x'],lat=f['geometry']['y']) for f in features])
p=gpd.GeoDataFrame(p,geometry=gpd.points_from_xy(p.lon,p.lat),crs=4326)
# Statistics Finland municipality boundaries, 2025, generalized 1:1000000.
base='https://geo.stat.fi/geoserver/tilastointialueet/wfs'
import xml.etree.ElementTree as ET
r=requests.get(base,params=dict(service='WFS',request='GetCapabilities',version='2.0.0'),timeout=120);r.raise_for_status()
root=ET.fromstring(r.content)
names=[x.text for x in root.findall('.//{*}FeatureType/{*}Name')]
print('AVAILABLE MUNICIPALITY LAYERS',[n for n in names if 'kunta' in n.lower()])
candidates=[n for n in names if 'kunta' in n.lower() and '2025' in n and 'kunta1000k_' in n.lower()]
assert candidates, 'No 2025 municipality layer found'
for layer in candidates:
    r=requests.get(base,params=dict(service='WFS',version='2.0.0',request='GetFeature',typeNames=layer,outputFormat='application/json',srsName='EPSG:4326'),timeout=120)
    if r.ok: break
    print('BOUNDARY REQUEST FAILED',layer,r.status_code,r.text[:500])
r.raise_for_status()
m=gpd.read_file(io.BytesIO(r.content)).to_crs(4326)
print('BOUNDARY COLUMNS',list(m.columns))
assert 'nimi' in m.columns
p=gpd.sjoin(p,m[['nimi','geometry']],how='left',predicate='within').drop(columns='index_right')
assert not p.id.duplicated().any()
def norm(x):
    import unicodedata
    return ''.join(c for c in unicodedata.normalize('NFKD',str(x).lower()) if c.isalnum())
p['key']=p.nimi.map(norm)
r=requests.get('https://suomenuusiutuvat.fi/media/tuotannossa-olevat-tuulivoimalat-30.6.2026.xlsx',timeout=120);r.raise_for_status()
t=pd.read_excel(io.BytesIO(r.content),sheet_name='Tuulivoimalat',header=3).iloc[:,[1,2,7,8,10,14,15]]
t.columns=['name','municipality','kw','year','height','active','demolish']
for c in ['kw','year','height','active','demolish']: t[c]=pd.to_numeric(t[c],errors='coerce')
t=t[t.kw.gt(0)&t.year.notna()&t.name.notna()].copy()
t['key']=t.municipality.map(norm)
# Assign spatial points to closest weather location in metric CRS.
s=gpd.GeoDataFrame({'city':[x[0] for x in POINTS]},geometry=gpd.points_from_xy([x[2] for x in POINTS],[x[1] for x in POINTS]),crs=4326).to_crs(3067)
p=gpd.sjoin_nearest(p.to_crs(3067),s,how='left',distance_col='distance_m').drop(columns='index_right')
# Municipality-level distribution, not an asserted individual turbine match.
shares=p.dropna(subset=['nimi']).groupby(['key','city']).size().rename('count').reset_index()
shares['share']=shares['count']/shares.groupby('key')['count'].transform('sum')
# Fallback for municipalities without points: nearest weather point to municipal representative point.
m['key']=m.nimi.map(norm)
m=m.to_crs(3067);m.geometry=m.representative_point()
fallback=gpd.sjoin_nearest(m[['key','geometry']],s,how='left').drop_duplicates('key')
fallback=fallback[~fallback.key.isin(shares.key)][['key','city']].assign(share=1.,count=0)
shares=pd.concat([shares,fallback],ignore_index=True)
joined=t.merge(shares,on='key',how='left')
joined['allocated_mw']=joined.kw*joined.share/1000
print('UNMATCHED MUNICIPALITIES',joined.loc[joined.city.isna(),'municipality'].unique())
print('SPATIAL COVERAGE',p.nimi.notna().mean())
print('CAPACITY COVERAGE',joined.allocated_mw.sum()/(t.kw.sum()/1000))
assert joined.allocated_mw.sum()/(t.kw.sum()/1000)>.95
out=pathlib.Path('wind_join');out.mkdir(exist_ok=True)
# Conservative year-only availability: commissioned from following January, removed at start of demolition year.
# Historical spatial shares are a retrospective proxy, not point-in-time known data.
rows=[]
for year in range(2021,2028):
    a=joined[(joined.year<year)&(joined.demolish.isna()|joined.demolish.gt(year))]
    for city,mw in a.groupby('city').allocated_mw.sum().items(): rows.append(dict(year=year,city=city,proxy_mw=mw))
weights=pd.DataFrame(rows)
weights['share']=weights.proxy_mw/weights.groupby('year').proxy_mw.transform('sum')
cap=pd.read_csv(next(pathlib.Path('capacity_download').rglob('wind_capacity.csv')))
cap['timestamp']=pd.to_datetime(cap.timestamp,utc=True)
cap['year']=cap.timestamp.dt.year
result=cap.merge(weights,on='year',how='left')
result['regional_mw']=result.capacity_mw*result.share
assert result.regional_mw.notna().all()
assert np.allclose(result.groupby('timestamp').regional_mw.sum(),cap.set_index('timestamp').capacity_mw.sort_index())
weights.to_csv(out/'annual_spatial_weights.csv',index=False)
result.to_csv(out/'regional_capacity_history.csv.gz',index=False)
print('REGIONAL WEIGHTS',weights.to_string(index=False))
print('ROWS',len(result))
