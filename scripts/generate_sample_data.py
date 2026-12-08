"""Generate SYNTHETIC sample datasets for SOCIALIQ.

The values are random but seeded, so the output is reproducible. They are NOT real
social media data and are labelled as such in the application. The generator
injects a few missing values, negative numbers, invalid dates and duplicate rows so
the data-cleaning pipeline has something real to fix.

Usage:  python scripts/generate_sample_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

N_POSTS = 900
N_COMMENTS = 2200
START_DATE = pd.Timestamp("2025-01-01")
DAYS = 365

PLATFORM_CONFIG = {
    "Instagram": {"weight": 0.40, "types": ["reel", "image", "carousel"], "followers": 25_000, "view_mult": 1.0, "base_rate": 0.040},
    "YouTube": {"weight": 0.30, "types": ["long_video", "short"], "followers": 60_000, "view_mult": 3.0, "base_rate": 0.030},
    "Facebook": {"weight": 0.30, "types": ["image", "video", "link", "text"], "followers": 40_000, "view_mult": 1.5, "base_rate": 0.024},
}
TYPE_MULT = {"reel": 1.45, "short": 1.35, "video": 1.25, "long_video": 1.0, "carousel": 1.2,
             "image": 1.0, "link": 0.7, "text": 0.6}
CATEGORIES = ["Fitness", "Food", "Travel", "Technology", "Fashion", "Education", "Entertainment"]
CATEGORY_MULT = {"Fitness": 1.1, "Food": 1.2, "Travel": 1.15, "Technology": 0.9,
                 "Fashion": 1.05, "Education": 0.85, "Entertainment": 1.3}
HOUR_MULT = np.array([0.5, 0.4, 0.3, 0.3, 0.3, 0.4, 0.6, 0.8, 1.0, 1.1, 1.2, 1.2,
                      1.1, 1.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.5, 1.4, 1.1, 0.8])
HOUR_WEIGHTS = HOUR_MULT / HOUR_MULT.sum()

POSITIVE_COMMENTS = [
    "Love this!", "Amazing work, keep it up!", "This is so helpful, thank you!",
    "Absolutely brilliant content.", "Great tips, really inspiring!", "Beautiful shot, loved it!",
    "Excellent explanation, very clear.", "This made my day, awesome!",
]
NEGATIVE_COMMENTS = [
    "This was boring and too long.", "Honestly disappointing, not what I expected.",
    "Terrible audio quality, hard to follow.", "Worst video I have seen this week.",
    "This is confusing and a waste of time.", "Meh, I did not like this at all.",
    "Too slow, I lost interest halfway.",
]
NEUTRAL_COMMENTS = [
    "What camera did you use for this?", "Can you make a part two?",
    "Which city was this filmed in?", "Is there a Hindi version?", "Saw this on Tuesday.",
    "Which app is used for the edit?", "Please share the link to the template.",
]


def generate_posts(rng):
    platforms = list(PLATFORM_CONFIG)
    weights = [PLATFORM_CONFIG[p]["weight"] for p in platforms]
    rows = []
    for i in range(N_POSTS):
        platform = rng.choice(platforms, p=weights)
        cfg = PLATFORM_CONFIG[platform]
        day_offset = int(rng.integers(0, DAYS))
        hour = int(rng.choice(24, p=HOUR_WEIGHTS))
        minute = int(rng.integers(0, 60))
        timestamp = START_DATE + pd.Timedelta(days=day_offset, hours=hour, minutes=minute)
        content_type = str(rng.choice(cfg["types"]))
        category = str(rng.choice(CATEGORIES))
        followers = int(cfg["followers"] * (1 + 0.35 * day_offset / DAYS) * rng.uniform(0.95, 1.05))
        hashtags = int(np.clip(rng.poisson(6), 0, 30))
        caption_length = int(np.clip(rng.normal(140, 50), 10, 300))
        weekend = timestamp.dayofweek >= 5
        hashtag_factor = 1.1 if 3 <= hashtags <= 8 else 1.0
        rate = (cfg["base_rate"] * TYPE_MULT[content_type] * CATEGORY_MULT[category] * HOUR_MULT[hour]
                * (1.1 if weekend else 1.0) * hashtag_factor * rng.lognormal(0, 0.25))
        interactions = followers * rate
        likes = interactions * rng.uniform(0.75, 0.85)
        comments = interactions * rng.uniform(0.05, 0.10)
        shares = max(interactions - likes - comments, 0)
        views = followers * cfg["view_mult"] * TYPE_MULT[content_type] * rng.uniform(0.2, 1.2)
        rows.append({
            "post_id": f"{platform[:2].upper()}-{i + 1:05d}",
            "platform": platform,
            "post_date": timestamp.strftime("%Y-%m-%d %H:%M"),
            "content_type": content_type,
            "category": category,
            "caption_length": caption_length,
            "hashtags": hashtags,
            "likes": int(likes),
            "comments": int(comments),
            "shares": int(shares),
            "views": int(views),
            "followers": followers,
        })
    posts = pd.DataFrame(rows)

    # Realistic data-quality issues for the cleaning pipeline to handle
    for col, share in (("likes", 0.02), ("views", 0.05), ("caption_length", 0.02)):
        posts.loc[posts.sample(frac=share, random_state=1).index, col] = np.nan
    posts.loc[posts.sample(n=2, random_state=2).index, "likes"] = -5
    posts.loc[posts.sample(n=3, random_state=3).index, "post_date"] = "not-a-date"
    duplicates = posts.sample(n=6, random_state=4)
    return pd.concat([posts, duplicates], ignore_index=True)


def generate_comments(rng, posts):
    clean = posts.dropna(subset=["post_date"])
    clean = clean[pd.to_datetime(clean["post_date"], errors="coerce").notna()]
    rows = []
    for _ in range(N_COMMENTS):
        post = clean.iloc[int(rng.integers(0, len(clean)))]
        roll = rng.random()
        if roll < 0.45:
            text, label = rng.choice(POSITIVE_COMMENTS), "Positive"
        elif roll < 0.70:
            text, label = rng.choice(NEGATIVE_COMMENTS), "Negative"
        else:
            text, label = rng.choice(NEUTRAL_COMMENTS), "Neutral"
        post_time = pd.to_datetime(post["post_date"])
        comment_time = post_time + pd.Timedelta(hours=int(rng.integers(1, 96)))
        rows.append({
            "platform": post["platform"],
            "post_id": post["post_id"],
            "comment_date": comment_time.strftime("%Y-%m-%d %H:%M"),
            "comment_text": str(text),
            "intended_sentiment": label,  # reference label used only by the test-suite accuracy check
        })
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(config.RANDOM_STATE)
    posts = generate_posts(rng)
    comments = generate_comments(rng, posts)
    config.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    posts.to_csv(config.SAMPLE_DIR / "posts_sample.csv", index=False)
    comments.to_csv(config.SAMPLE_DIR / "comments_sample.csv", index=False)
    print(f"Wrote {len(posts)} synthetic post rows -> {config.SAMPLE_DIR / 'posts_sample.csv'}")
    print(f"Wrote {len(comments)} synthetic comment rows -> {config.SAMPLE_DIR / 'comments_sample.csv'}")


if __name__ == "__main__":
    main()
