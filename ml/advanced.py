"""Chronological engagement evaluation and weekly interaction forecasting."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml.models import CATEGORICAL_FEATURES, NUMERIC_FEATURES, _features
from utils.helpers import ModelError


def _pipeline(model):
    return Pipeline([('prep', ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES),
        ('num', StandardScaler(), NUMERIC_FEATURES),
    ])), ('model', model)])


def _candidates(include_xgboost):
    result = {'Median baseline': DummyRegressor(strategy='median'),
              'Ridge': Ridge(alpha=1),
              'Random Forest': RandomForestRegressor(n_estimators=120, max_depth=8, min_samples_leaf=4, random_state=42, n_jobs=2),
              'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)}
    if include_xgboost:
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ModelError('Install requirements-ml.txt to enable XGBoost.') from exc
        result['XGBoost'] = XGBRegressor(n_estimators=120, max_depth=4, learning_rate=.05, subsample=.85,
                                        colsample_bytree=.85, random_state=42, n_jobs=2, objective='reg:squarederror')
    return result


def _predict(model, X):
    return np.maximum(0, model.predict(X))


def _metrics(y, pred):
    return {'MAE': float(mean_absolute_error(y, pred)), 'RMSE': float(mean_squared_error(y, pred)**.5),
            'R2': float(r2_score(y, pred)) if len(y) > 1 and np.ptp(y) > 0 else np.nan}


def evaluate_engagement(posts, include_xgboost=False):
    """Select by validation MAE; evaluate on untouched later dates. No outcome features."""
    df = posts.copy()
    df['date'] = pd.to_datetime(df['post_date'], errors='coerce').dt.normalize()
    df['engagement_rate'] = pd.to_numeric(df['engagement_rate'], errors='coerce')
    df = df[df['date'].notna() & np.isfinite(df['engagement_rate']) & (df['engagement_rate'] >= 0)].sort_values('date')
    days = df['date'].drop_duplicates().tolist()
    if len(df) < 60 or len(days) < 15:
        raise ModelError('Advanced ML requires at least 60 valid posts across 15 distinct dates.')
    cutoff1, cutoff2 = days[int(len(days)*.6)], days[int(len(days)*.8)]
    train = df[df.date < cutoff1]; val = df[(df.date >= cutoff1) & (df.date < cutoff2)]; test = df[df.date >= cutoff2]
    if min(len(train), len(val), len(test)) < 5:
        raise ModelError('At least five posts are required in each chronological split.')
    Xtr, Xv, Xt = map(_features, (train, val, test))
    ytr, yv, yt = [d.engagement_rate.to_numpy() for d in (train,val,test)]
    candidates = _candidates(include_xgboost)
    rows, preds, fitted = [], pd.DataFrame({'post_date':test.date.to_numpy(), 'actual':yt}), {}
    for name, estimator in candidates.items():
        model = _pipeline(estimator)
        model.fit(Xtr, ytr)
        val_mae = mean_absolute_error(yv, _predict(model, Xv))
        model.fit(pd.concat([Xtr,Xv]), np.concatenate([ytr,yv]))
        pred = _predict(model, Xt)
        rows.append({'model':name, 'validation_MAE':float(val_mae), **_metrics(yt,pred)})
        preds[name] = pred
        fitted[name] = model
    metrics = pd.DataFrame(rows).sort_values('validation_MAE').reset_index(drop=True)
    winner = metrics.loc[0,'model']
    def scorer(model, X, y):
        return -mean_absolute_error(y, _predict(model, X))
    pi = permutation_importance(fitted[winner], Xt, yt, scoring=scorer, n_repeats=5, random_state=42)
    importance = pd.DataFrame({'feature':Xt.columns, 'MAE_increase':pi.importances_mean,
                               'std':pi.importances_std}).sort_values('MAE_increase',ascending=False)
    splits = pd.DataFrame([{'split':name,'posts':len(part),'first_date':part.date.min(),'last_date':part.date.max()}
                           for name, part in [('Train',train),('Validation',val),('Test',test)]])
    return {'metrics':metrics,'predictions':preds,'winner':winner,'model':fitted[winner], 'importance':importance,'splits':splits}


def predict_scenario(result, scenario):
    return float(_predict(result['model'], _features(pd.DataFrame([scenario])))[0])


def weekly_interactions(posts):
    """Aggregate recorded interactions by Monday-start week; exclude edge weeks."""
    d = pd.DataFrame({'date':pd.to_datetime(posts.post_date, errors='coerce'),
                      'interactions':pd.to_numeric(posts.total_interactions, errors='coerce')}).dropna()
    d = d[np.isfinite(d.interactions) & (d.interactions >= 0)]
    if d.empty:
        raise ModelError('No valid interaction history.')
    week = d.set_index('date').interactions.resample('W-MON', label='left', closed='left').sum().iloc[1:-1]
    if len(week) < 16:
        raise ModelError('Forecasting requires at least 16 interior weeks of dated history.')
    return week.astype(float)


def _next(history, method):
    if method == 'Last week': return float(history[-1])
    if method == '4-week mean': return float(np.mean(history[-4:]))
    if method == '8-week mean': return float(np.mean(history[-8:]))
    raise ValueError(method)


def forecast_interactions(posts, horizon=4):
    """Choose on rolling validation; report separate rolling test; refit on all history."""
    if not 1 <= horizon <= 12:
        raise ModelError('Horizon must be 1–12 weeks.')
    series = weekly_interactions(posts); values = series.to_numpy()
    test_start = int(len(values)*.8); val_start = max(8, int(len(values)*.6))
    methods = ['Last week','4-week mean','8-week mean']
    def errors(start,end,method):
        return _metrics(values[start:end], np.array([_next(values[:i],method) for i in range(start,end)]))
    rows = []
    for method in methods:
        rows.append({'model':method,'validation_MAE':errors(val_start,test_start,method)['MAE'],
                     **errors(test_start,len(values),method)})
    metrics = pd.DataFrame(rows).sort_values('validation_MAE').reset_index(drop=True)
    winner = metrics.loc[0,'model']
    history = list(values); future = []
    # Bridge the excluded final observed week; return only subsequent weeks.
    history.append(max(0,_next(history,winner)))
    for _ in range(horizon):
        future.append(max(0,_next(history,winner))); history.append(future[-1])
    dates = pd.date_range(series.index[-1]+pd.Timedelta(weeks=2),periods=horizon,freq='W-MON')
    backtest = pd.DataFrame({'week':series.index[test_start:], 'actual':values[test_start:],
                             'predicted':[_next(values[:i],winner) for i in range(test_start,len(values))]})
    return {'history':series.rename('interactions').rename_axis('week').reset_index(), 'winner':winner,
            'metrics':metrics,'forecast':pd.DataFrame({'week':dates,'predicted_interactions':future}), 'backtest':backtest}
