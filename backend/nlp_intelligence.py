"""Phase 2: local inference, exploratory topic discovery and observed hashtags."""
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from backend import sentiment

MODELS = {
    'sentiment': 'cardiffnlp/twitter-roberta-base-sentiment-latest',
    'emotion': 'j-hartmann/emotion-english-distilroberta-base',
}
LABELS = {
    'sentiment': {'positive', 'neutral', 'negative'},
    'emotion': {'anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise'},
}
HASHTAG = re.compile(r'(?<![\w#])#(\w+)', re.UNICODE)


@lru_cache(maxsize=2)
def load_classifier(task):
    """Download weights on first use; inference stays on the local machine."""
    from transformers import pipeline
    return pipeline('text-classification', model=MODELS[task], device=-1,
                    trust_remote_code=False)


def classify(texts, task, classifier=None, batch_size=16):
    """Explicit task labels, top-class score, batched inference; never fake a fallback."""
    if task not in MODELS:
        raise ValueError('Unknown NLP task.')
    texts = [str(t) for t in texts]
    if not texts:
        return pd.DataFrame(columns=[task, task + '_confidence'])
    if task == 'sentiment':
        # Cardiff model card recommends normalizing mentions and links.
        texts = [' '.join('@user' if w.startswith('@') and len(w) > 1 else
                          'http' if w.startswith('http') else w
                          for w in t.split()) for t in texts]
    pipe = classifier if classifier is not None else load_classifier(task)
    output = pipe(texts, truncation=True, max_length=512, batch_size=batch_size)
    if len(output) != len(texts):
        raise ValueError('Classifier returned an unexpected number of results.')
    rows = []
    for item in output:
        if isinstance(item, list):
            item = max(item, key=lambda x: x['score'])
        label, score = str(item['label']).lower(), float(item['score'])
        if label not in LABELS[task] or not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Unexpected model label or confidence.')
        rows.append((label.title(), score))
    return pd.DataFrame(rows, columns=[task, task + '_confidence'])


def analyze(comments, tasks=(), classifiers=None):
    out = sentiment.analyze_comments(comments).reset_index(drop=True)
    out = out.rename(columns={'sentiment_label': 'baseline_sentiment',
                              'sentiment_score': 'baseline_polarity'})
    for task in tasks:
        result = classify(out['comment_text'], task, (classifiers or {}).get(task))
        out = pd.concat([out, result], axis=1)
    return out


def discover_topics(texts, n_topics=4):
    """TF-IDF + NMF; return dominant-topic counts and top weighted terms."""
    docs = [str(x) for x in texts if pd.notna(x) and str(x).strip()]
    columns = ['topic', 'keywords', 'documents']
    if len(docs) < 3:
        return pd.DataFrame(columns=columns)
    vectorizer = TfidfVectorizer(stop_words='english', min_df=1, max_features=5000,
                                 ngram_range=(1, 2), token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]{2,}\b')
    try:
        matrix = vectorizer.fit_transform(docs)
    except ValueError:
        return pd.DataFrame(columns=columns)
    k = min(max(1, int(n_topics)), matrix.shape[0], matrix.shape[1])
    model = NMF(n_components=k, init='nndsvda', random_state=42, max_iter=500)
    weights = model.fit_transform(matrix)
    terms = vectorizer.get_feature_names_out()
    assigned = weights[weights.max(axis=1) > 0].argmax(axis=1)
    rows = []
    for i, component in enumerate(model.components_):
        top = [terms[j] for j in component.argsort()[::-1][:6] if component[j] > 0]
        rows.append((f'Topic {i+1}', ', '.join(top), int((assigned == i).sum())))
    return pd.DataFrame(rows, columns=columns)


def hashtag_counts(texts):
    """Count actual hashtags once per comment, case-insensitively."""
    counts = Counter()
    for text in texts:
        if pd.notna(text):
            counts.update(set('#' + tag.casefold() for tag in HASHTAG.findall(str(text))))
    return pd.DataFrame(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])),
                        columns=['hashtag', 'comments'])


def hashtag_trends(comments):
    """Weekly observed hashtag counts; no claims about wider social media trends."""
    columns = ['week', 'hashtag', 'comments']
    if 'comment_date' not in comments:
        return pd.DataFrame(columns=columns)
    dates = pd.to_datetime(comments['comment_date'], errors='coerce')
    rows = []
    for date, text in zip(dates, comments['comment_text']):
        if pd.notna(date) and pd.notna(text):
            for tag in set('#' + t.casefold() for t in HASHTAG.findall(str(text))):
                rows.append((date.to_period('W').start_time, tag))
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns[:2]).groupby(columns[:2]).size().reset_index(name='comments')
