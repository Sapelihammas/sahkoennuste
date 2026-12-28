"""Private matched historical price comparison of newly selected own wind model.
Only aggregate results published; the actual Fingrid blend is prospective only.
"""
import json
from pathlib import Path
import pandas as pd
from evaluate_wind_forecast import hourly_actual
from wind_hybrid_model import short_frame,load_regional,save
from wind_price_shadow import oof_own
from regional_wind_research import attach_regional,price_comparison,BASE_CACHE,LOAD,CAP

AS_OF='2026-12-27T08:00:00Z'

def run():
    base=pd.read_pickle(BASE_CACHE)
    issue=pd.Timestamp(AS_OF).tz_convert('Europe/Helsinki').tz_localize(None).normalize()
    wind=short_frame(load_regional(),hourly_actual('history/wind_power.csv'))
    wind=wind[wind.origin<issue]
    wind=oof_own(wind)
    d,audit=attach_regional(base,'regional_wind_cache')
    d=d.merge(wind[['origin','target','exact_run','own_mw']],on=['origin','target','exact_run'],how='left',validate='one_to_one')
    result=price_comparison(d,base,AS_OF,'own_mw',issue)
    previous=json.loads(Path('evaluation/regional_wind_experiment.json').read_text())['price_comparison']
    result['previous_regional']=previous['models']['selected_regional_wind']
    result['same_training_row_counts_as_previous']=result['matched_training_rows']==previous['matched_training_rows']
    result['as_of']=AS_OF
    result['note']='Earlier test period already inspected. This is the new own weather-only wind estimator substituted into the private price experiment, not historical Fingrid hybrid performance. No restricted derived forecasts published.'
    save('evaluation/wind_price_experiment.json',result)
if __name__=='__main__':run()
