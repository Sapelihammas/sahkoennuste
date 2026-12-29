"""Private directional market notices and import-stress proxies.
The nameplate ceilings and regional balances are scenario inputs, not an
estimate of simultaneously feasible commercial imports or a physical reserve.
"""
import numpy as np
import pandas as pd
from market_outage_features import parse_revision,load_revisions,overlay,STEP
from collect_gfs_runs import expected_targets

CORRIDORS={'se1':('SE1','FI'),'se3':('SE3','FI'),'ee':('EE','FI')}
REVERSE={f'{a}→{b}':k for k,(a,b) in CORRIDORS.items()}
DIRECTIONAL=[f'{k}_reported_import_loss_mw' for k in CORRIDORS]
FRACTIONS=[f'{k}_reported_import_loss_fraction' for k in CORRIDORS]
BALANCES={'se1':'se_north_surplus_forecast_mw','se3':'se_south_surplus_forecast_mw','ee':'ee_surplus_forecast_mw'}
REFERENCE=['se1_reference_ceiling_mw']
INTERACTIONS=[f'{k}_import_help_proxy_mw' for k in CORRIDORS]+[f'{k}_blocked_help_proxy_mw' for k in CORRIDORS]+['fi_import_stress_proxy_mw','fi_nuclear_import_stress_proxy_mw']
FEATURES=DIRECTIONAL+FRACTIONS+REFERENCE+INTERACTIONS
# The source has different pre-Aurora capacity assumptions; 1500 is the
# upper reference of the previously published 1200/1500 MW range, not a
# guaranteed capacity. 1900 is the officially announced new maximum.
# For a historically simulated origin, no increase before commissioning.
AURORA=pd.Timestamp('2025-11-13')


def one_origin(latest,origin):
    hours=expected_targets(origin);t0=hours[0].value;t1=hours[-1].value+4*STEP;n=len(hours)*4
    loss={k:np.zeros(n) for k in CORRIDORS};fraction={k:np.zeros(n) for k in CORRIDORS}
    for r in latest.values():
        if r.max_end<=t0:continue
        for p in r.periods:
            if p.kind!='border' or p.group not in REVERSE or p.stop<=t0 or p.start>=t1:continue
            k=REVERSE[p.group]
            overlay(loss[k],p,t0,t1)
            if p.installed>0:
                # Identical quarter-bin overlap treatment as the MW loss.
                from dataclasses import replace
                overlay(fraction[k],replace(p,mw=min(1.,p.mw/p.installed)),t0,t1)
            else:
                # An active loss without a documented denominator must not
                # be silently turned into zero fractional loss.
                from dataclasses import replace
                overlay(fraction[k],replace(p,mw=1.),t0,t1)
    x=pd.DataFrame({'origin':pd.Timestamp(origin),'target':hours})
    for k in CORRIDORS:
        x[f'{k}_reported_import_loss_mw']=loss[k].reshape(-1,4).mean(axis=1)
        x[f'{k}_reported_import_loss_fraction']=fraction[k].reshape(-1,4).mean(axis=1)
    return x


def notice_grid(revisions,origins):
    """Strictly latest published revision by the fixed 08 UTC issue.
    Max-overlap per corridor, not an additive sum of duplicated notices.
    Zero means no restriction reported in this archive, not unconstrained.
    """
    revisions=sorted(revisions,key=lambda r:(r.published,r.version));latest={};i=0;parts=[]
    for origin in sorted(set(pd.Timestamp(x) for x in origins)):
        cutoff=origin.tz_localize('UTC').value+8*60*60*10**9
        while i<len(revisions) and revisions[i].published<=cutoff:
            r=revisions[i];old=latest.get(r.thread)
            if old is None or r.version>=old.version:latest[r.thread]=r
            i+=1
        parts.append(one_origin(latest,origin))
    return pd.concat(parts,ignore_index=True)


def build_grid(path,origins):
    revisions,audit=load_revisions(path,parse_revision)
    return notice_grid(revisions,origins),audit


def attach(frame,grid):
    z=frame.merge(grid,on=['origin','target'],how='left',validate='one_to_one')
    if len(z)!=len(frame) or not np.isfinite(z[DIRECTIONAL+FRACTIONS]).all().all():raise ValueError('Incomplete corridor notice history')
    if not ((z[FRACTIONS]>=0)&(z[FRACTIONS]<=1)).all().all():raise ValueError('Invalid reported loss fraction')
    z['se1_reference_ceiling_mw']=np.where((z.origin>=AURORA)&(z.date>=AURORA),1900.,1500.)
    ceilings={'se1':z.se1_reference_ceiling_mw,'se3':1200.,'ee':1016.}
    for k,col in BALANCES.items():
        if not np.isfinite(z[col]).all():raise ValueError('Missing regional balance forecast')
        potential=np.minimum(z[col].clip(lower=0),ceilings[k]);fraction=z[f'{k}_reported_import_loss_fraction']
        # Cap each balance separately; do not treat summed nameplate MW as
        # net import capacity. Use a statistical attenuation feature only.
        z[f'{k}_import_help_proxy_mw']=potential*(1-fraction)
        z[f'{k}_blocked_help_proxy_mw']=potential*fraction
    help_mw=z[[f'{k}_import_help_proxy_mw' for k in CORRIDORS]].sum(axis=1)
    z['fi_import_stress_proxy_mw']=z.predicted_net_load_mw-help_mw
    z['fi_nuclear_import_stress_proxy_mw']=z.fi_import_stress_proxy_mw+z.market_nuclear_out
    return z
