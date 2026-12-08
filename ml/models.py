"""Machine-learning layer.

* Engagement prediction: Random Forest Regressor and Linear Regression (scikit-learn pipelines).
* Audience clustering: K-Means with automatic k selection via the silhouette score.
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from utils.helpers import ModelError, get_logger

logger = get_logger("ml")

TARGET = "engagement_rate"
CATEGORICAL_FEATURES = ["platform", "content_type", "category", "day_of_week"]
NUMERIC_FEATURES = ["post_hour", "caption_length", "hashtags", "followers", "is_weekend"]
CLUSTER_FEATURES = ["likes", "comments", "shares", "engagement_rate", "post_hour", "followers"]
SEGMENT_TIERS = ["Dormant", "Casual", "Engaged", "Highly Engaged", "Super Fans", "Viral Core"]


def _features(df):
    """Select model features; derives the is_weekend flag from the weekday."""
    data = df.copy()
    data["is_weekend"] = data["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)
    return data[CATEGORICAL_FEATURES + NUMERIC_FEATURES]


def _preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("num", StandardScaler(), NUMERIC_FEATURES),
    ])


def _clean_feature_name(name):
    return name.replace("cat__", "").replace("num__", "")


def train_engagement_models(df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE):
    """Train Random Forest and Linear Regression to predict engagement rate.

    Returns a dict with fitted models, a metrics table, test-set predictions and
    Random Forest feature importances.
    """
    if len(df) < config.MIN_ROWS_FOR_ML:
        raise ModelError(
            f"At least {config.MIN_ROWS_FOR_ML} posts are needed to train the models (found {len(df)})."
        )
    X = _features(df)
    y = df[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    candidates = {
        "Random Forest": Pipeline([
            ("prep", _preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=200, max_depth=10, min_samples_leaf=2, random_state=random_state)),
        ]),
        "Linear Regression": Pipeline([
            ("prep", _preprocessor()),
            ("model", LinearRegression()),
        ]),
    }

    cv_folds = min(5, len(X) // 5)
    metrics, predictions = [], pd.DataFrame({"actual": y_test.to_numpy()})
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        predictions[name] = pred
        cv_scores = cross_val_score(pipeline, X, y, cv=cv_folds, scoring="r2")
        metrics.append({
            "model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "R2": r2_score(y_test, pred),
            f"CV_R2_mean ({cv_folds}-fold)": cv_scores.mean(),
            "CV_R2_std": cv_scores.std(),
        })
        logger.info("%s trained: R2=%.3f", name, metrics[-1]["R2"])

    rf_pipeline = candidates["Random Forest"]
    names = rf_pipeline.named_steps["prep"].get_feature_names_out()
    importance = pd.DataFrame({
        "feature": [_clean_feature_name(n) for n in names],
        "importance": rf_pipeline.named_steps["model"].feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return {
        "models": candidates,
        "metrics": pd.DataFrame(metrics).round(4),
        "predictions": predictions.round(3),
        "feature_importance": importance.round(4),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }


def predict_engagement(models, scenario):
    """Predict engagement rate (%) for a hypothetical post using every trained model."""
    X = _features(pd.DataFrame([scenario]))
    return {name: round(max(float(model.predict(X)[0]), 0.0), 3) for name, model in models.items()}


def _tier_names(k):
    if k == 1:
        return [SEGMENT_TIERS[0]]
    indices = [round(i * (len(SEGMENT_TIERS) - 1) / (k - 1)) for i in range(k)]
    return [SEGMENT_TIERS[i] for i in indices]


def cluster_audience(df, k=None, k_min=2, k_max=6, random_state=config.RANDOM_STATE):
    """Group posts into audience-response segments with K-Means.

    If k is None, the value in [k_min, k_max] with the highest silhouette score is used.
    """
    feats = df[CLUSTER_FEATURES].dropna()
    if len(feats) < max(k_max + 1, 10):
        raise ModelError("Not enough complete posts to form audience segments.")
    scaled = StandardScaler().fit_transform(feats)

    evaluations = []
    for n in range(k_min, k_max + 1):
        model = KMeans(n_clusters=n, n_init=10, random_state=random_state).fit(scaled)
        evaluations.append({
            "k": n,
            "inertia": round(float(model.inertia_), 2),
            "silhouette": round(float(silhouette_score(scaled, model.labels_)), 4),
        })
    evaluation = pd.DataFrame(evaluations)
    chosen = int(evaluation.loc[evaluation["silhouette"].idxmax(), "k"]) if k is None else int(k)

    model = KMeans(n_clusters=chosen, n_init=10, random_state=random_state).fit(scaled)
    assigned = feats.copy()
    assigned["raw_cluster"] = model.labels_
    summary = (
        assigned.groupby("raw_cluster")
        .agg(
            posts=("likes", "size"),
            avg_likes=("likes", "mean"),
            avg_comments=("comments", "mean"),
            avg_shares=("shares", "mean"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_followers=("followers", "mean"),
            avg_post_hour=("post_hour", "mean"),
        )
        .reset_index()
        .sort_values("avg_engagement_rate")
        .reset_index(drop=True)
    )
    summary["segment"] = _tier_names(chosen)
    mapping = dict(zip(summary["raw_cluster"], summary["segment"]))
    assigned["segment"] = assigned["raw_cluster"].map(mapping)
    logger.info("Clustered %d posts into k=%d segments", len(assigned), chosen)
    return {
        "assignments": assigned,
        "summary": summary.round(2),
        "evaluation": evaluation,
        "k": chosen,
    }
