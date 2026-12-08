"""Sentiment analysis for social media comments (TextBlob polarity with a lexicon fallback)."""
import re
from collections import Counter

import pandas as pd

import config
from utils.helpers import get_logger, round_numeric

logger = get_logger("sentiment")

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:  # pragma: no cover - only when TextBlob is not installed
    TEXTBLOB_AVAILABLE = False
    logger.warning("TextBlob not installed; using the built-in lexicon fallback.")

try:
    from nltk.corpus import stopwords as _nltk_stopwords
    STOPWORDS = set(_nltk_stopwords.words("english"))
except Exception:  # NLTK corpus not downloaded -> use a built-in list
    STOPWORDS = {
        "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "to", "of", "in", "on",
        "for", "with", "this", "that", "it", "i", "you", "we", "they", "my", "your", "our", "at", "by",
        "as", "so", "if", "just", "from", "have", "has", "had", "do", "does", "did", "not", "no", "can",
        "will", "would", "what", "which", "who", "how", "there", "their", "about", "into", "than", "then",
        "too", "very", "me", "he", "she", "his", "her", "its", "all", "one", "get", "got", "really",
    }

POSITIVE_WORDS = {
    "love", "loved", "great", "amazing", "awesome", "good", "nice", "excellent", "helpful", "best",
    "fantastic", "thanks", "thank", "beautiful", "perfect", "enjoyed", "wonderful", "inspiring",
    "brilliant", "clear", "superb", "favorite", "lovely",
}
NEGATIVE_WORDS = {
    "bad", "boring", "hate", "hated", "worst", "terrible", "awful", "slow", "poor", "disappointing",
    "confusing", "waste", "annoying", "meh", "lost", "long", "disliked", "dislike", "unhelpful",
}
_TOKEN = re.compile(r"[a-z']+")


def _lexicon_polarity(text):
    """Fallback polarity in [-1, 1] from a small positive/negative lexicon."""
    tokens = _TOKEN.findall(text.lower())
    pos = sum(token in POSITIVE_WORDS for token in tokens)
    neg = sum(token in NEGATIVE_WORDS for token in tokens)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def polarity_score(text):
    """Polarity score in [-1, 1] for one comment (TextBlob when available)."""
    text = str(text)
    if TEXTBLOB_AVAILABLE:
        try:
            return float(TextBlob(text).sentiment.polarity)
        except Exception:
            logger.warning("TextBlob failed on one comment; using lexicon fallback.")
    return _lexicon_polarity(text)


def label_from_score(score):
    """Map a polarity score to Positive / Neutral / Negative using configured thresholds."""
    if score >= config.SENTIMENT_POS_THRESHOLD:
        return "Positive"
    if score <= config.SENTIMENT_NEG_THRESHOLD:
        return "Negative"
    return "Neutral"


def analyze_comments(df):
    """Return a copy of the comments with sentiment_score and sentiment_label columns."""
    out = df.copy()
    out["sentiment_score"] = out["comment_text"].map(polarity_score).round(4).astype(float)
    out["sentiment_label"] = out["sentiment_score"].map(label_from_score)
    return out


def sentiment_distribution(df):
    """Counts and percentages for each sentiment label."""
    counts = df["sentiment_label"].value_counts().reindex(config.SENTIMENT_LABELS, fill_value=0)
    total = max(int(counts.sum()), 1)
    return pd.DataFrame({
        "label": counts.index,
        "count": counts.values,
        "percentage": (counts.values / total * 100).round(2),
    })


def sentiment_by_platform(df):
    """Sentiment label counts for each platform."""
    table = pd.crosstab(df["platform"], df["sentiment_label"])
    return table.reindex(columns=config.SENTIMENT_LABELS, fill_value=0).reset_index()


def sentiment_trend(df, freq="W"):
    """Average sentiment score and label counts per period (requires comment_date)."""
    dated = df.dropna(subset=["comment_date"]).copy()
    if dated.empty:
        return pd.DataFrame(columns=["period", "positive", "neutral", "negative", "avg_score"])
    dated["period"] = dated["comment_date"].dt.to_period(freq).dt.to_timestamp()
    counts = pd.crosstab(dated["period"], dated["sentiment_label"]).reindex(
        columns=config.SENTIMENT_LABELS, fill_value=0)
    avg = dated.groupby("period")["sentiment_score"].mean()
    out = counts.assign(avg_score=avg).reset_index()
    out = out.rename(columns={"Positive": "positive", "Neutral": "neutral", "Negative": "negative"})
    return round_numeric(out, 3)


def top_keywords(df, label, n=10):
    """Most frequent meaningful words among comments with the given label."""
    texts = df.loc[df["sentiment_label"] == label, "comment_text"]
    tokens = [t for t in _TOKEN.findall(" ".join(texts).lower()) if len(t) > 2 and t not in STOPWORDS]
    return pd.DataFrame(Counter(tokens).most_common(n), columns=["word", "count"])
