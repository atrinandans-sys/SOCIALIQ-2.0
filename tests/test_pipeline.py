"""Automated tests for every SOCIALIQ module.

Run with:  python -m pytest -q
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from backend import analytics, recommender, sentiment, social_api
from backend.data_loader import prepare_comments, prepare_posts, read_dataset
from database import db_manager
from ml import models as ml
from utils.helpers import CredentialError, DataValidationError, ModelError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def sample_files():
    """Generate the synthetic sample datasets if they are missing."""
    if not (config.SAMPLE_DIR / "posts_sample.csv").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_sample_data.py")], check=True)


@pytest.fixture(scope="session")
def posts():
    raw = read_dataset(config.SAMPLE_DIR / "posts_sample.csv", "posts_sample.csv")
    df, _ = prepare_posts(raw)
    return df


@pytest.fixture(scope="session")
def comments():
    raw = read_dataset(config.SAMPLE_DIR / "comments_sample.csv", "comments_sample.csv")
    df, _ = prepare_comments(raw)
    return df


# ------------------------------------------------------------ data management
def test_unsupported_file_type_is_rejected():
    with pytest.raises(DataValidationError):
        read_dataset(b"hello", "notes.txt")


def test_missing_required_column_is_reported(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"platform": ["Instagram"], "likes": [10]}).to_csv(path, index=False)
    raw = read_dataset(path, "bad.csv")
    with pytest.raises(DataValidationError, match="Missing required post column"):
        prepare_posts(raw)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("platform,post_date,likes,comments,shares,followers\n")
    with pytest.raises(DataValidationError):
        read_dataset(path, "empty.csv")


def test_excel_upload_is_supported(tmp_path):
    df = pd.DataFrame({
        "Platform": ["instagram", "youtube"], "Post Date": ["2025-02-01 19:00", "2025-02-03 20:00"],
        "Likes": [120, 300], "Comments": [10, 25], "Shares": [5, 9], "Followers": [1000, 5000],
    })
    path = tmp_path / "upload.xlsx"
    df.to_excel(path, index=False)
    raw = read_dataset(path, "upload.xlsx")
    clean, _ = prepare_posts(raw)
    assert set(clean["platform"]) == {"Instagram", "YouTube"}
    assert clean["engagement_rate"].between(0, 100).all()


def test_cleaning_removes_duplicates_and_missing_values(posts):
    assert not posts["likes"].isna().any()
    assert (posts["likes"] >= 0).all()
    assert posts["post_id"].is_unique
    assert set(posts["platform"]) <= set(config.PLATFORM_LIST)
    assert posts["post_date"].notna().all()


def test_cleaning_report_counts_issues():
    raw = read_dataset(config.SAMPLE_DIR / "posts_sample.csv", "posts_sample.csv")
    _, report = prepare_posts(raw)
    assert report["exact_duplicates_removed"] >= 1
    assert report["invalid_dates_removed"] >= 1
    assert report["negative_values_nullified"] >= 1
    assert report["missing_values_imputed"] > 0
    assert report["rows_clean"] < report["rows_received"]


def test_empty_comments_are_removed():
    raw = pd.DataFrame({"platform": ["ig", "yt"], "comment_text": ["Nice", "   "]})
    clean, report = prepare_comments(raw)
    assert len(clean) == 1
    assert report["empty_comments_removed"] == 1
    assert clean.iloc[0]["platform"] == "Instagram"


# ---------------------------------------------------------------- analytics
def test_kpis_are_consistent(posts):
    kpi = analytics.compute_kpis(posts)
    assert kpi["total_posts"] == len(posts)
    assert kpi["total_interactions"] == pytest.approx(
        kpi["total_likes"] + kpi["total_comments"] + kpi["total_shares"])
    assert 0 < kpi["avg_engagement_rate"] < 50


def test_platform_comparison_covers_all_platforms(posts):
    comp = analytics.platform_comparison(posts)
    assert set(comp["platform"]) == set(posts["platform"])
    assert comp["posts"].sum() == len(posts)


def test_follower_growth_is_positive_on_sample(posts):
    growth = analytics.follower_growth(posts, "M")
    assert {"platform", "period", "followers", "growth_pct"} <= set(growth.columns)
    assert growth.groupby("platform")["followers"].apply(lambda s: s.iloc[-1] >= s.iloc[0]).all()


def test_top_posts_sorted_descending(posts):
    top = analytics.top_posts(posts, n=5)
    assert len(top) == 5
    assert top["engagement_rate"].is_monotonic_decreasing


def test_engagement_heatmap_has_weekday_rows(posts):
    heat = analytics.engagement_heatmap(posts)
    assert list(heat.index) == config.DAY_ORDER


# ---------------------------------------------------------------- sentiment
def test_sentiment_scores_direction():
    assert sentiment.polarity_score("I love this, it is amazing and helpful") > 0
    assert sentiment.polarity_score("This is terrible and boring, a waste of time") < 0


def test_sentiment_labels_are_valid(comments):
    scored = sentiment.analyze_comments(comments.head(300))
    assert set(scored["sentiment_label"]) <= set(config.SENTIMENT_LABELS)
    assert scored["sentiment_score"].between(-1, 1).all()


def test_sentiment_accuracy_against_reference_labels():
    """The classifier should agree with the reference labels for the synthetic comments."""
    raw = pd.read_csv(config.SAMPLE_DIR / "comments_sample.csv")
    scored = sentiment.analyze_comments(raw.rename(columns={"comment_text": "comment_text"}))
    accuracy = (scored["sentiment_label"] == raw["intended_sentiment"]).mean()
    print(f"\nSentiment agreement with reference labels: {accuracy:.3f}")
    assert accuracy >= 0.80


def test_sentiment_distribution_sums_to_100(comments):
    dist = sentiment.sentiment_distribution(sentiment.analyze_comments(comments))
    assert dist["percentage"].sum() == pytest.approx(100, abs=0.2)


def test_sentiment_trend_and_keywords(comments):
    scored = sentiment.analyze_comments(comments)
    trend = sentiment.sentiment_trend(scored, "W")
    assert not trend.empty
    assert {"positive", "neutral", "negative", "avg_score"} <= set(trend.columns)
    keywords = sentiment.top_keywords(scored, "Positive", 5)
    assert len(keywords) <= 5 and "word" in keywords.columns


# ---------------------------------------------------------------------- ML
def test_engagement_models_train_and_evaluate(posts):
    result = ml.train_engagement_models(posts)
    metrics = result["metrics"].set_index("model")
    assert set(metrics.index) == {"Random Forest", "Linear Regression"}
    for name in metrics.index:
        assert np.isfinite(metrics.loc[name, "MAE"])
        assert np.isfinite(metrics.loc[name, "RMSE"])
    assert metrics.loc["Random Forest", "R2"] > 0.3
    assert result["feature_importance"]["importance"].sum() == pytest.approx(1.0, abs=0.01)


def test_predictions_are_non_negative(posts):
    result = ml.train_engagement_models(posts)
    scenario = {
        "platform": "Instagram", "content_type": "reel", "category": "Food", "day_of_week": "Saturday",
        "post_hour": 19, "caption_length": 140, "hashtags": 6, "followers": 30000,
    }
    preds = ml.predict_engagement(result["models"], scenario)
    assert set(preds) == {"Random Forest", "Linear Regression"}
    assert all(value >= 0 for value in preds.values())


def test_training_requires_minimum_rows(posts):
    with pytest.raises(ModelError):
        ml.train_engagement_models(posts.head(5))


def test_kmeans_segments_with_requested_k(posts):
    result = ml.cluster_audience(posts, k=4)
    assert result["k"] == 4
    assert result["assignments"]["segment"].nunique() == 4
    assert len(result["summary"]) == 4


def test_kmeans_auto_k_is_within_range(posts):
    result = ml.cluster_audience(posts)
    assert 2 <= result["k"] <= 6
    assert len(result["evaluation"]) == 5


# ---------------------------------------------------------- recommendations
def test_best_posting_times_are_ranked(posts):
    slots = recommender.best_posting_times(posts, top_n=3)
    assert len(slots) <= 3
    assert slots["avg_engagement_rate"].is_monotonic_decreasing
    assert slots["day_of_week"].isin(config.DAY_ORDER).all()


def test_recommendations_are_actionable(posts, comments):
    recs = recommender.generate_recommendations(posts, comments)
    assert len(recs) >= 3
    required = {"priority", "area", "title", "detail", "action"}
    assert all(required <= set(item) for item in recs)
    ranks = [item["priority_rank"] for item in recs]
    assert ranks == sorted(ranks)


def test_category_ranking_orders_by_engagement(posts):
    ranking = recommender.category_ranking(posts, "category")
    assert ranking["avg_engagement_rate"].is_monotonic_decreasing


# ----------------------------------------------------------------- database
def test_database_round_trip(tmp_path, monkeypatch, posts, comments):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    db_manager.init_db()

    dataset_id = db_manager.save_dataset("unit test posts", "posts", "sample", posts)
    loaded = db_manager.load_posts(dataset_id)
    assert len(loaded) == len(posts)
    assert pd.api.types.is_datetime64_any_dtype(loaded["post_date"])

    listing = db_manager.list_datasets("posts")
    assert listing.iloc[0]["name"] == "unit test posts"

    comment_id = db_manager.save_dataset("unit test comments", "comments", "sample", comments)
    assert len(db_manager.load_comments(comment_id)) == len(comments)

    db_manager.save_analysis(dataset_id, "ml_metrics", {"r2": 0.5})
    stored = db_manager.load_analysis(dataset_id, "ml_metrics")
    assert stored["payload"] == {"r2": 0.5}
    assert db_manager.load_analysis(dataset_id, "missing") is None

    db_manager.delete_dataset(dataset_id)
    assert db_manager.load_posts(dataset_id).empty


def test_invalid_table_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    db_manager.init_db()
    with pytest.raises(Exception):
        db_manager.save_dataset("x", "users", "upload", pd.DataFrame())


# ------------------------------------------------------------- official APIs
def test_api_without_credentials_is_refused(monkeypatch):
    for key in ["YOUTUBE_API_KEY", "YOUTUBE_CHANNEL_ID", "INSTAGRAM_ACCESS_TOKEN",
                "INSTAGRAM_BUSINESS_ID", "FACEBOOK_PAGE_TOKEN", "FACEBOOK_PAGE_ID"]:
        monkeypatch.delenv(key, raising=False)
    assert all(not configured for configured in social_api.credential_status().values())
    with pytest.raises(CredentialError):
        social_api.fetch_youtube_channel_stats()
    with pytest.raises(CredentialError):
        social_api.fetch_instagram_account_stats()


# ---------------------------------------------------------------- app smoke
def test_streamlit_app_renders_every_page(tmp_path, monkeypatch):
    """Drive the real Streamlit script: load sample data and visit every page without exceptions."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from auth import hash_password

    from frontend.pages import PAGE_NAMES

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "app_test.db")
    password = "Test-only-password-123"
    monkeypatch.setenv("SOCIALIQ_PASSWORD_HASH", hash_password(password))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    assert not any(b.label == "Load sample posts" for b in at.button)
    at.text_input[0].set_value(password)
    next(b for b in at.button if b.label == "Unlock dashboard").click().run()
    assert not at.exception, at.exception

    load_posts_btn = [b for b in at.button if b.label == "Load sample posts"]
    assert load_posts_btn, "Load sample posts button not found"
    load_posts_btn[0].click().run()
    assert not at.exception, at.exception

    load_comments_btn = [b for b in at.button if b.label == "Load sample comments"]
    load_comments_btn[0].click().run()
    assert not at.exception, at.exception

    for page in PAGE_NAMES:
        at.radio(key="page").set_value(page).run()
        assert not at.exception, f"Page '{page}' raised: {at.exception}"

    at.radio(key="theme").set_value("Light").run()
    assert not at.exception, at.exception
    assert at.session_state["theme"] == "Light"
