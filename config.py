"""Central configuration for SOCIALIQ (paths, constants and column schemas)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DIR = DATA_DIR / "sample"
LOG_DIR = BASE_DIR / "logs"
DB_PATH = Path(os.getenv("SOCIALIQ_DB_PATH", DATA_DIR / "socialiq.db"))

for _folder in (DATA_DIR, SAMPLE_DIR, LOG_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

APP_NAME = "SOCIALIQ 2.0"
TAGLINE = "AI-Powered Social Media Analytics"

PLATFORM_LIST = ["Instagram", "YouTube", "Facebook"]
PLATFORM_ALIASES = {
    "instagram": "Instagram", "ig": "Instagram", "insta": "Instagram",
    "youtube": "YouTube", "yt": "YouTube",
    "facebook": "Facebook", "fb": "Facebook",
}

# ---- Dataset schemas -------------------------------------------------------
REQUIRED_POST_COLUMNS = ["platform", "post_date", "likes", "comments", "shares", "followers"]
NUMERIC_POST_COLUMNS = ["likes", "comments", "shares", "views", "followers", "hashtags", "caption_length"]
CATEGORICAL_POST_COLUMNS = {"content_type": "Unknown", "category": "General"}
REQUIRED_COMMENT_COLUMNS = ["platform", "comment_text"]

# Columns persisted to SQLite (order matters for the database table).
POST_COLUMNS = [
    "platform", "post_id", "post_date", "post_hour", "day_of_week", "content_type",
    "category", "caption_length", "hashtags", "likes", "comments", "shares", "views",
    "followers", "total_interactions", "engagement_rate",
]
COMMENT_COLUMNS = ["platform", "post_id", "comment_date", "comment_text", "sentiment_label", "sentiment_score"]

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SENTIMENT_LABELS = ["Positive", "Neutral", "Negative"]

# ---- Model / analytics settings -------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_ROWS_FOR_ML = 20
MIN_POSTS_PER_SLOT = 4
SENTIMENT_POS_THRESHOLD = 0.05
SENTIMENT_NEG_THRESHOLD = -0.05
