"""AI recommendation engine: posting times, content insights and prioritised actions.

The engine is data-driven: every recommendation is derived from statistics computed
on the user's own historical data, and each one states the evidence behind it.
"""
import pandas as pd

import config
from backend import analytics
from backend import sentiment as sentiment_engine
from utils.helpers import get_logger

logger = get_logger("recommender")
PRIORITY_LABELS = {1: "High", 2: "Medium", 3: "Low"}


def _rec(rank, area, title, detail, action):
    return {
        "priority": PRIORITY_LABELS[rank],
        "priority_rank": rank,
        "area": area,
        "title": title,
        "detail": detail,
        "action": action,
    }


def _uplift(best, worst):
    """Percentage by which the best value exceeds the worst (0 when undefined)."""
    return (best - worst) / worst * 100 if worst > 0 else 0.0


def best_posting_times(df, top_n=5, min_posts=config.MIN_POSTS_PER_SLOT):
    """Weekday + hour slots with the highest average engagement (needs enough posts per slot)."""
    grouped = (
        df.groupby(["day_of_week", "post_hour"])
        .agg(posts=("post_id", "count"), avg_engagement_rate=("engagement_rate", "mean"))
        .reset_index()
    )
    eligible = grouped[grouped["posts"] >= min_posts]
    if eligible.empty:
        return eligible
    return eligible.sort_values("avg_engagement_rate", ascending=False).head(top_n).round(2).reset_index(drop=True)


def category_ranking(df, column, min_posts=3):
    """Rank a categorical column (category or content_type) by average engagement rate."""
    grouped = (
        df.groupby(column)
        .agg(
            posts=("post_id", "count"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_interactions=("total_interactions", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["posts"] >= min_posts]
    return grouped.sort_values("avg_engagement_rate", ascending=False).round(2).reset_index(drop=True)


def content_improvement_tips(df):
    """Evidence-based caption-length and hashtag suggestions as dicts with topic and text."""
    tips = []
    if int((df["caption_length"] > 0).sum()) >= 10:
        bins = [0, 80, 150, 250, 10**9]
        labels = ["short (under 80 chars)", "medium (80-150 chars)", "long (150-250 chars)", "very long (250+ chars)"]
        buckets = pd.cut(df["caption_length"], bins=bins, labels=labels, right=False)
        stats = df.groupby(buckets, observed=True)["engagement_rate"].agg(["mean", "count"])
        stats = stats[stats["count"] >= 3]
        if len(stats) >= 2:
            best = stats["mean"].idxmax()
            tips.append({
                "topic": "caption length",
                "text": f"Captions that are {best} earn the highest average engagement "
                        f"({stats.loc[best, 'mean']:.2f}%). Aim for this length in your next caption.",
            })
    if int((df["hashtags"] > 0).sum()) >= 10:
        buckets = pd.cut(df["hashtags"], bins=[-1, 2, 5, 10, 10**9], labels=["0-2", "3-5", "6-10", "11+"])
        stats = df.groupby(buckets, observed=True)["engagement_rate"].agg(["mean", "count"])
        stats = stats[stats["count"] >= 3]
        if len(stats) >= 2:
            best = stats["mean"].idxmax()
            tips.append({
                "topic": "hashtag count",
                "text": f"Posts with {best} hashtags perform best ({stats.loc[best, 'mean']:.2f}% average engagement). "
                        "Avoid hashtag stuffing beyond this range.",
            })
    return tips


def generate_recommendations(posts, comments=None):
    """Build a prioritised list of actionable recommendations from the datasets."""
    recs = []
    if posts is None or posts.empty:
        return recs

    # 1. Best posting time
    slots = best_posting_times(posts, top_n=1)
    if not slots.empty:
        row = slots.iloc[0]
        hour = int(row["post_hour"])
        recs.append(_rec(
            1, "Posting Time",
            f"Publish on {row['day_of_week']}s around {hour:02d}:00",
            f"This slot averages {row['avg_engagement_rate']:.2f}% engagement across "
            f"{int(row['posts'])} posts, the strongest historical window.",
            f"Schedule your next key post for {row['day_of_week']} at {hour:02d}:00 and compare it with your average after two weeks.",
        ))

    # 2. Content format and category
    for column, area in (("content_type", "Content Format"), ("category", "Content Category")):
        ranking = category_ranking(posts, column)
        if len(ranking) >= 2:
            best, worst = ranking.iloc[0], ranking.iloc[-1]
            gap = _uplift(best["avg_engagement_rate"], worst["avg_engagement_rate"])
            recs.append(_rec(
                1 if gap >= 20 else 2, area,
                f"Prioritise '{best[column]}' {'formats' if column == 'content_type' else 'content'}",
                f"'{best[column]}' averages {best['avg_engagement_rate']:.2f}% engagement versus "
                f"{worst['avg_engagement_rate']:.2f}% for '{worst[column]}' ({gap:.0f}% difference).",
                f"Increase the share of '{best[column]}' in your content calendar and reduce '{worst[column]}' posts.",
            ))

    # 3. Caption and hashtag improvements
    for tip in content_improvement_tips(posts):
        recs.append(_rec(
            2, "Caption & Hashtags", f"Optimise {tip['topic']}", tip["text"],
            f"Apply the suggested {tip['topic']} to your next five posts and track the change.",
        ))

    # 4. Platform focus
    platform_rate = posts.groupby("platform")["engagement_rate"].mean()
    best_platform = platform_rate.idxmax()
    recs.append(_rec(
        2, "Platform", f"Lean into {best_platform}",
        f"{best_platform} delivers the highest average engagement rate ({platform_rate.max():.2f}%).",
        f"Allocate more creative time to {best_platform} and adapt your best-performing formats for it.",
    ))
    growth = analytics.follower_growth(posts, "M")
    avg_growth = growth.groupby("platform")["growth_pct"].mean().dropna()
    if len(avg_growth) >= 2:
        slowest = avg_growth.idxmin()
        recs.append(_rec(
            2, "Audience Growth", f"Accelerate follower growth on {slowest}",
            f"{slowest} has the lowest average monthly follower growth ({avg_growth.min():.2f}% per month).",
            f"Run a {slowest}-specific series, collaborate with creators in your niche and add a clear call to follow.",
        ))

    # 5. Engagement trend (last three months vs the three before)
    monthly = posts.assign(period=posts["post_date"].dt.to_period("M")).groupby("period")["total_interactions"].mean()
    if len(monthly) >= 6:
        recent, previous = monthly.iloc[-3:].mean(), monthly.iloc[-6:-3].mean()
        change = (recent - previous) / previous * 100 if previous else 0.0
        if change <= -5:
            recs.append(_rec(
                1, "Engagement Trend", "Engagement is declining",
                f"Average interactions per post fell {abs(change):.1f}% over the last three months.",
                "Test new hooks in the first three seconds, refresh thumbnails and reply to comments within the first hour.",
            ))
        elif change >= 5:
            recs.append(_rec(
                3, "Engagement Trend", "Engagement is growing",
                f"Average interactions per post rose {change:.1f}% over the last three months.",
                "Keep the current content mix and document what changed so you can repeat it.",
            ))

    # 6. Audience sentiment
    if comments is not None and not comments.empty:
        scored = sentiment_engine.analyze_comments(comments)
        dist = sentiment_engine.sentiment_distribution(scored).set_index("label")["percentage"]
        negative, positive = float(dist.get("Negative", 0)), float(dist.get("Positive", 0))
        if negative >= 25:
            recs.append(_rec(
                1, "Audience Sentiment", "Respond to negative feedback",
                f"{negative:.1f}% of comments are negative.",
                "Reply publicly to criticism, pin clarifying answers and address the most repeated complaint in your next post.",
            ))
        elif positive >= 50:
            recs.append(_rec(
                3, "Audience Sentiment", "Amplify positive feedback",
                f"{positive:.1f}% of comments are positive.",
                "Share highlighted praise (with permission) and invite engaged viewers to share your content.",
            ))

    recs.sort(key=lambda item: item["priority_rank"])
    logger.info("Generated %d recommendations", len(recs))
    return recs
