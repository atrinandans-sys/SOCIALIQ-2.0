"""Phase 3 dashboard: chronological model evaluation and weekly forecasting."""
import pandas as pd
import plotly.express as px
import streamlit as st
from frontend.theme import section_header, style_fig
from ml.advanced import evaluate_engagement, predict_scenario, forecast_interactions
from utils.helpers import ModelError


def _download(label, data, name):
    st.download_button(label, data.to_csv(index=False).encode('utf-8'), name, 'text/csv')


def render(posts, posts_id):
    section_header('Advanced ML & Forecasting', 'Chronological model evaluation, pre-post scenarios and weekly recorded interaction forecasts.')
    st.warning('Demo data may be synthetic or unverified. Existing cleaning may have imputed values across the entire dataset. Scores are exploratory, not proof of real-world accuracy or causal effects.')
    platform = st.selectbox('Platform filter', ['All platforms'] + sorted(posts.platform.dropna().unique().tolist()), key='phase3_platform')
    subset = posts if platform == 'All platforms' else posts[posts.platform == platform]
    signature = (posts_id, platform)
    tab1, tab2 = st.tabs(['Model evaluation & what-if', 'Weekly forecast'])
    with tab1:
        st.caption('Same-day posts stay together. First 60% of dates train, next 20% validate, last 20% test. Selection uses validation MAE only; candidates refit on train + validation before test.')
        xgb = st.checkbox('Include optional XGBoost', key='phase3_xgb')
        if st.button('Train & evaluate models', type='primary'):
            st.session_state.pop('phase3_eval', None)
            try:
                with st.spinner('Training models and evaluating chronological holdout...'):
                    st.session_state['phase3_eval'] = (signature, xgb, evaluate_engagement(subset, xgb))
            except ModelError as exc:
                st.warning(str(exc))
        stored = st.session_state.get('phase3_eval')
        if stored and stored[:2] == (signature,xgb):
            r = stored[2]
            st.metric('Selected by validation MAE', r['winner'])
            st.dataframe(r['splits'], hide_index=True)
            st.dataframe(r['metrics'].round(4), hide_index=True)
            st.caption('MAE and RMSE are percentage-point errors; lower is better. R² may be negative. The median baseline is a valid winner.')
            p = r['predictions']; fig = px.scatter(p, x='actual', y=r['winner'], labels={'actual':'Actual engagement (%)',r['winner']:'Predicted engagement (%)'})
            lo, hi = min(p.actual.min(),p[r['winner']].min()), max(p.actual.max(),p[r['winner']].max())
            fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi,line={'dash':'dash','color':'gray'})
            st.plotly_chart(style_fig(fig), use_container_width=True)
            st.plotly_chart(style_fig(px.bar(r['importance'],x='MAE_increase',y='feature',orientation='h',title='Holdout permutation importance')),use_container_width=True)
            st.caption('Importance is the change in error after shuffling a feature; negative values can occur. Not causal.')
            _download('Export model metrics',r['metrics'],'advanced_ml_metrics.csv')
            _download('Export test predictions',p,'advanced_ml_predictions.csv')
            st.subheader('What-if engagement prediction')
            with st.form('phase3_scenario'):
                c1,c2,c3=st.columns(3)
                scenario={'platform':c1.selectbox('Platform',sorted(subset.platform.unique())),
                          'content_type':c2.selectbox('Content type',sorted(subset.content_type.unique())),
                          'category':c3.selectbox('Category',sorted(subset.category.unique())),
                          'day_of_week':c1.selectbox('Weekday',['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']),
                          'post_hour':c2.slider('Posting hour',0,23,12),
                          'caption_length':c3.number_input('Caption length',min_value=0,value=100),
                          'hashtags':c1.number_input('Hashtag count',min_value=0,value=5),
                          'followers':c2.number_input('Follower count',min_value=1,value=1000)}
                if st.form_submit_button('Predict engagement'):
                    st.metric('Estimated engagement rate',f'{predict_scenario(r,scenario):.3f}%')
            st.caption('Uses the selected train + validation model. Inputs must describe a post before publication.')
    with tab2:
        st.caption('Forecasts weekly total recorded interactions by post date, not the date interactions occurred. First/last observed weeks are excluded; empty interior weeks are treated as zero recorded activity. Missing exports can distort forecasts.')
        horizon = st.slider('Weeks ahead',1,12,4,key='phase3_horizon')
        if st.button('Run weekly forecast'):
            st.session_state.pop('phase3_forecast',None)
            try:
                st.session_state['phase3_forecast']=(signature,horizon,forecast_interactions(subset,horizon))
            except ModelError as exc:
                st.warning(str(exc))
        stored=st.session_state.get('phase3_forecast')
        if stored and stored[:2]==(signature,horizon):
            r=stored[2]
            st.metric('Selected forecast method',r['winner'])
            st.dataframe(r['metrics'].round(3),hide_index=True)
            history=r['history'].rename(columns={'interactions':'value'}).assign(series='Recorded history')
            future=r['forecast'].rename(columns={'predicted_interactions':'value'}).assign(series='Forecast')
            st.plotly_chart(style_fig(px.line(pd.concat([history,future]),x='week',y='value',color='series',markers=True)),use_container_width=True)
            st.dataframe(r['forecast'].round(2),hide_index=True)
            _download('Export weekly forecast',r['forecast'],'weekly_interaction_forecast.csv')
            _download('Export rolling test predictions',r['backtest'],'forecast_backtest.csv')
            st.caption('Rolling one-week-ahead validation/test errors are not a guarantee of multi-week forecast accuracy. The excluded final observed week is bridged with one recursive prediction; displayed forecasts start the following Monday. No calibrated prediction interval is claimed.')
