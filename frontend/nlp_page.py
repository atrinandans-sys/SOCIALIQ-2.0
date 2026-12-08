"""NLP Intelligence page; expensive inference only runs after explicit action."""
import pandas as pd
import plotly.express as px
import streamlit as st
from backend import nlp_intelligence as nlp
from frontend.theme import section_header, style_fig


def render(comments, dataset_id):
    section_header('NLP Intelligence Lab', 'Compare baseline and transformer predictions, explore emotions and discover topics.')
    if comments is None or comments.empty:
        st.info('Load and select a comments dataset in Data Management first.')
        return
    st.caption('English text models • local CPU inference • exploratory results, not verified ground truth.')
    with st.expander('Optional transformer setup'):
        st.code('python -m pip install --default-timeout=120 --retries 5 -r requirements-nlp.txt', language='bash')
        st.write('First use downloads pretrained weights from Hugging Face. Later runs reuse the local cache. No API key is needed. Comment text is processed locally. Start with 25 comments on CPU.')
    platforms = sorted(comments['platform'].dropna().unique().tolist())
    with st.form('nlp_controls'):
        chosen = st.multiselect('Platforms', platforms, default=platforms)
        limit = st.selectbox('Maximum comments (random sample, seed 42)', [25, 100, 250, 500, 1000], index=0)
        use_sentiment = st.checkbox('RoBERTa sentiment model')
        use_emotion = st.checkbox('DistilRoBERTa emotion model')
        topics = st.slider('Number of topics', 2, 8, 4)
        run = st.form_submit_button('Run NLP analysis', type='primary')
    key = 'phase2_nlp_result'
    if run:
        st.session_state.pop(key, None)
        selected = comments.loc[comments['platform'].isin(chosen)].copy()
        selected = selected.loc[selected['comment_text'].fillna('').astype(str).str.strip().ne('')]
        if selected.empty:
            st.warning('No comments match your filters.')
            return
        sample = selected.sample(n=min(limit, len(selected)), random_state=42).reset_index(drop=True)
        tasks = tuple(t for t, enabled in [('sentiment', use_sentiment), ('emotion', use_emotion)] if enabled)
        errors = []
        with st.spinner('Analysing comments locally…'):
            scored = nlp.analyze(sample)
            for task in tasks:
                try:
                    result = nlp.classify(sample['comment_text'], task)
                    scored = pd.concat([scored, result], axis=1)
                except Exception as exc:
                    errors.append(f'{task.title()} model unavailable: {type(exc).__name__}: {str(exc)[:300]}')
            st.session_state[key] = {'id': dataset_id, 'scored': scored, 'topics': nlp.discover_topics(sample['comment_text'], topics),
                                     'tags': nlp.hashtag_counts(selected['comment_text']), 'trends': nlp.hashtag_trends(selected),
                                     'total': len(selected), 'platforms': chosen, 'errors': errors}
    result = st.session_state.get(key)
    if not result or result['id'] != dataset_id:
        st.info('Choose settings and run the analysis. Without transformer selections, the baseline, topics and hashtag analysis work offline.')
        return
    scored = result['scored']
    st.caption(f"Last run: {len(scored):,} sampled comments / {result['total']:,} matching comments; platforms: {', '.join(result['platforms'])}. Change settings and run again to update.")
    for err in result['errors']:
        st.warning(err + ' — baseline results remain available. Check optional installation and model download connectivity.')
    a, b, c = st.tabs(['Sentiment & emotions', 'Topics & hashtags', 'Results & export'])
    with a:
        for column, title in [('baseline_sentiment', 'Baseline sentiment (TextBlob / lexicon)'), ('sentiment', 'RoBERTa sentiment'), ('emotion', 'DistilRoBERTa emotion')]:
            if column not in scored:
                continue
            counts = scored[column].value_counts().rename_axis('label').reset_index(name='comments')
            st.plotly_chart(style_fig(px.bar(counts, x='label', y='comments', color='label', title=title)), key='nlp_chart_'+column)
        if 'sentiment' in scored:
            agreement = (scored['baseline_sentiment'] == scored['sentiment']).mean()
            st.metric('Model agreement (not accuracy)', f'{agreement:.1%}')
            st.dataframe(pd.crosstab(scored['baseline_sentiment'], scored['sentiment']), use_container_width=True)
    with b:
        st.markdown('**Discovered topics — TF-IDF + NMF**')
        st.caption('Topics are groups of weighted keywords, not verified semantic categories; counts exclude documents with no usable terms.')
        if result['topics'].empty:
            st.info('Not enough usable text for topic discovery.')
        else:
            st.dataframe(result['topics'], hide_index=True)
        st.markdown('**Observed hashtags in all matching comments**')
        if result['tags'].empty:
            st.info('No explicit hashtags found. The posts dataset contains hashtag counts, not hashtag names; names cannot be reconstructed.')
        else:
            st.dataframe(result['tags'].head(30), hide_index=True)
            trend = result['trends']
            if not trend.empty:
                top = result['tags'].head(8)['hashtag']
                st.plotly_chart(style_fig(px.line(trend[trend['hashtag'].isin(top)], x='week', y='comments', color='hashtag', markers=True, title='Observed weekly hashtag mentions')), key='nlp_hashtag_trend')
    with c:
        st.caption('Confidence is the model top-class score, not a calibrated probability of correctness. Export includes comment text; keep it private.')
        st.dataframe(scored, hide_index=True)
        st.download_button('Download NLP predictions (CSV)', scored.to_csv(index=False).encode('utf-8-sig'), 'socialiq_nlp_predictions.csv', 'text/csv')
        st.download_button('Download discovered topics (CSV)', result['topics'].to_csv(index=False).encode('utf-8-sig'), 'socialiq_topics.csv', 'text/csv')
        st.download_button('Download observed hashtags (CSV)', result['tags'].to_csv(index=False).encode('utf-8-sig'), 'socialiq_hashtags.csv', 'text/csv')
