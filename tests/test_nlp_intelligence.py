import pandas as pd
import pytest
from backend import nlp_intelligence as nlp


def test_classifier_batch_mapping():
    def fake(texts, **kwargs):
        assert texts[0] == '@user http'
        assert kwargs['truncation'] and kwargs['max_length'] == 512
        return [{'label': 'positive', 'score': .9}, {'label': 'neutral', 'score': .7}]
    out = nlp.classify(['@abc https://example.com', 'okay'], 'sentiment', fake)
    assert list(out.sentiment) == ['Positive', 'Neutral']
    assert list(out.sentiment_confidence) == [.9, .7]


def test_emotion_and_baseline_alignment():
    df = pd.DataFrame({'comment_text': ['great', 'awful']}, index=[3, 9])
    def fake(texts, **kwargs):
        return [{'label': 'joy', 'score': .8}, {'label': 'anger', 'score': .9}]
    result = nlp.analyze(df, ('emotion',), {'emotion': fake})
    assert len(result) == 2 and list(result.emotion) == ['Joy', 'Anger']
    assert list(result.baseline_sentiment) == ['Positive', 'Negative']
    assert 'emotion' not in df


def test_invalid_label_fails():
    with pytest.raises(ValueError):
        nlp.classify(['test'], 'sentiment', lambda x, **kw: [{'label': 'unknown', 'score': .5}])


def test_topics():
    docs = ['camera photo lens', 'camera photo quality', 'great camera lens', 'football goal team', 'football match goal', 'team football match']
    result = nlp.discover_topics(docs, 2)
    assert len(result) == 2 and result.documents.sum() == 6
    assert 'camera' in ' '.join(result.keywords) and 'football' in ' '.join(result.keywords)
    assert nlp.discover_topics(['a', 'the', 'and']).empty


def test_hashtags_and_weekly_trend():
    df = pd.DataFrame({'comment_text': ['#AI #ai #ML', 'no tags', '#ai', None], 'comment_date': ['2026-01-01', '2026-01-02', '2026-01-08', None]})
    tags = nlp.hashtag_counts(df.comment_text).set_index('hashtag').comments
    assert tags.to_dict() == {'#ai': 2, '#ml': 1}
    trend = nlp.hashtag_trends(df)
    assert trend.comments.sum() == 3 and trend.week.nunique() == 2
    assert nlp.hashtag_counts(['plain text']).empty


def test_model_failure_not_disguised():
    def bad(texts, **kwargs):
        raise RuntimeError('unavailable')
    with pytest.raises(RuntimeError):
        nlp.classify(['test'], 'emotion', bad)
