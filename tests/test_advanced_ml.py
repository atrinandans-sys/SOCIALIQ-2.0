import numpy as np
import pandas as pd
import pytest
from backend.data_quality import load_portfolio_data
from ml.advanced import evaluate_engagement, forecast_interactions, predict_scenario, weekly_interactions
from utils.helpers import ModelError

@pytest.fixture(scope='module')
def posts():
    return load_portfolio_data()[0]

@pytest.fixture(scope='module')
def evaluation(posts):
    return evaluate_engagement(posts)

def test_chronological_splits(evaluation):
    s = evaluation['splits']
    assert s.last_date.iloc[0] < s.first_date.iloc[1]
    assert s.last_date.iloc[1] < s.first_date.iloc[2]
    assert len(evaluation['predictions']) == s.posts.iloc[2]
    assert evaluation['winner'] == evaluation['metrics'].sort_values('validation_MAE').model.iloc[0]
    assert np.isfinite(evaluation['metrics'][['MAE','RMSE']]).all().all()

def test_scenario_and_features(evaluation):
    scenario = dict(platform='Instagram',content_type='reel',category='General',day_of_week='Monday',post_hour=12,caption_length=100,hashtags=5,followers=1000)
    assert predict_scenario(evaluation,scenario) >= 0
    assert not {'likes','shares','comments','total_interactions','views','engagement_rate'} & set(evaluation['importance'].feature)

def test_xgboost(posts):
    pytest.importorskip('xgboost')
    result=evaluate_engagement(posts,True)
    assert 'XGBoost' in result['metrics'].model.tolist()
    assert np.isfinite(result['predictions']['XGBoost']).all()

def test_forecast(posts):
    r=forecast_interactions(posts,4)
    assert len(r['forecast']) == 4
    assert (r['forecast'].predicted_interactions >= 0).all()
    last_observed = pd.Timestamp(posts.post_date.max()).to_period('W-SUN').start_time
    assert r['forecast'].week.min() > last_observed
    assert r['winner'] == r['metrics'].sort_values('validation_MAE').model.iloc[0]
    assert np.isfinite(r['backtest'].predicted).all()

def test_rolling_backtest_is_past_only(posts):
    r=forecast_interactions(posts,2)
    history=weekly_interactions(posts)
    window={'Last week':1,'4-week mean':4,'8-week mean':8}[r['winner']]
    for row in r['backtest'].itertuples():
        assert row.predicted == pytest.approx(history[history.index < row.week].tail(window).mean())

def test_insufficient_data(posts):
    with pytest.raises(ModelError): evaluate_engagement(posts.head(3))
    with pytest.raises(ModelError): forecast_interactions(posts.head(3))
    with pytest.raises(ModelError): forecast_interactions(posts,13)
