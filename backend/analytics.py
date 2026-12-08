"""Social media analytics: KPIs, platform comparison, engagement, follower growth and top posts."""
import config
from utils.helpers import round_numeric

TOP_POST_COLUMNS = [
    "post_id", "platform", "post_date", "content_type", "category",
    "likes", "comments", "shares", "followers", "engagement_rate",
]
CORRELATION_COLUMNS = [
    "likes", "comments", "shares", "followers", "engagement_rate",
    "post_hour", "caption_length", "hashtags",
]


def compute_kpis(df):
    """Headline KPIs for a posts DataFrame."""
    if df.empty:
        return {
            "total_posts": 0, "total_likes": 0.0, "total_comments": 0.0, "total_shares": 0.0,
            "total_interactions": 0.0, "avg_engagement_rate": 0.0, "latest_followers": 0.0, "platforms": 0,
        }
    latest_followers = df.sort_values("post_date").groupby("platform")["followers"].last().sum()
    return {
        "total_posts": int(len(df)),
        "total_likes": float(df["likes"].sum()),
        "total_comments": float(df["comments"].sum()),
        "total_shares": float(df["shares"].sum()),
        "total_interactions": float(df["total_interactions"].sum()),
        "avg_engagement_rate": round(float(df["engagement_rate"].mean()), 2),
        "latest_followers": float(latest_followers),
        "platforms": int(df["platform"].nunique()),
    }


def platform_comparison(df):
    """Compare Instagram, YouTube and Facebook on volume, interactions and engagement rate."""
    ordered = df.sort_values("post_date")
    out = ordered.groupby("platform").agg(
        posts=("post_id", "count"),
        likes=("likes", "sum"),
        comments=("comments", "sum"),
        shares=("shares", "sum"),
        total_interactions=("total_interactions", "sum"),
        avg_engagement_rate=("engagement_rate", "mean"),
        avg_interactions_per_post=("total_interactions", "mean"),
        latest_followers=("followers", "last"),
    )
    return round_numeric(out.reset_index(), 2)


def content_performance(df, column="content_type"):
    """Average engagement per content format or category, best first."""
    out = (
        df.groupby(column)
        .agg(
            posts=("post_id", "count"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_interactions=("total_interactions", "mean"),
            total_interactions=("total_interactions", "sum"),
        )
        .reset_index()
        .sort_values("avg_engagement_rate", ascending=False)
    )
    return round_numeric(out, 2)


def follower_growth(df, freq="M"):
    """Month-end follower counts per platform with net change and growth percentage."""
    ordered = df.sort_values("post_date").copy()
    ordered["period"] = ordered["post_date"].dt.to_period(freq).dt.to_timestamp()
    out = ordered.groupby(["platform", "period"])["followers"].last().reset_index()
    out["net_change"] = out.groupby("platform")["followers"].diff()
    out["growth_pct"] = out.groupby("platform")["followers"].pct_change() * 100
    return round_numeric(out, 2)


def interactions_trend(df, freq="M"):
    """Interactions and average engagement rate per period and platform."""
    d = df.copy()
    d["period"] = d["post_date"].dt.to_period(freq).dt.to_timestamp()
    out = (
        d.groupby(["period", "platform"])
        .agg(
            total_interactions=("total_interactions", "sum"),
            avg_engagement_rate=("engagement_rate", "mean"),
            posts=("post_id", "count"),
        )
        .reset_index()
    )
    return round_numeric(out, 2)


def top_posts(df, n=10, by="engagement_rate"):
    """The n best posts ranked by a chosen metric."""
    cols = [c for c in TOP_POST_COLUMNS if c in df.columns]
    return df.sort_values(by, ascending=False).head(n)[cols].reset_index(drop=True)


def engagement_heatmap(df):
    """Average engagement rate for every weekday and posting hour."""
    pivot = df.pivot_table(index="day_of_week", columns="post_hour", values="engagement_rate", aggfunc="mean")
    return pivot.reindex(config.DAY_ORDER).round(2)


def correlation_matrix(df):
    """Pearson correlations between the main numeric post attributes."""
    cols = [c for c in CORRELATION_COLUMNS if c in df.columns]
    return df[cols].corr().round(2)
