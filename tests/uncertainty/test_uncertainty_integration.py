import numpy as np
import pandas as pd

from src.uncertainty.pipeline import run_synthetic_contract


def test_end_to_end_contract_uses_only_given_directory(tmp_path):
    data=tmp_path/"data"; data.mkdir(); sid="S_20200102T000000Z"
    ht=pd.date_range("2020-01-01 00:15",periods=72,freq="20min",tz="UTC"); ft=pd.date_range("2020-01-02 00:15",periods=72,freq="20min",tz="UTC")
    cal=lambda t:{"year":t.year,"month":t.month,"day":t.day,"day_of_year":t.dayofyear,"month_sin":0.,"month_cos":1.,"day_of_year_sin":0.,"day_of_year_cos":1.,"time_of_day_sin":0.,"time_of_day_cos":1.}
    h=pd.DataFrame({"sample_id":sid,"station":"S","issue_time_utc":"2020-01-02T00:00:00Z","history_time_utc":ht.astype(str),"history_index":range(1,73),"sknt":np.linspace(1,5,72),"sknt__source":"observed",**cal(ht)})
    f=pd.DataFrame({"sample_id":sid,"target_time_utc":ft.astype(str),"lead":range(1,73),"wind_speed_knots":np.linspace(2,6,72),"target_weight":1.,**cal(ft)})
    d=pd.DataFrame({"sample_id":[sid],"issue_time_utc":["2020-01-02T00:00:00Z"],"eligible":[True],"partition":["development"],"development_role":["train"]})
    h.to_csv(data/"history_inputs.csv",index=False); f.to_csv(data/"future_targets.csv",index=False); d.to_csv(data/"daily_samples.csv",index=False)
    summary=run_synthetic_contract(data,tmp_path/"result",seed=7)
    assert summary["forecast_rows"]==72
    assert (tmp_path/"result"/"wind_forecast.csv").exists()
    assert (tmp_path/"result"/"repair_predictions.csv").exists()
