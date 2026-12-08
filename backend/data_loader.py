"""Data ingestion, validation, cleaning and preprocessing for posts and comments."""
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utils.helpers import DataValidationError, get_logger

logger = get_logger("loader")
SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")


def read_dataset(source, filename):
    """Read a CSV or Excel file (path or uploaded file object) into a DataFrame."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataValidationError(
            f"Unsupported file type '{ext or 'none'}'. Please upload a CSV or Excel (.xlsx/.xls) file."
        )
    try:
        df = pd.read_csv(source) if ext == ".csv" else pd.read_excel(source)
    except Exception as exc:
        logger.exception("Could not parse %s", filename)
        raise DataValidationError(f"Could not read '{filename}': {exc}") from exc
    if df.empty:
        raise DataValidationError(f"'{filename}' contains no data rows.")
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    logger.info("Read %d rows x %d columns from %s", len(df), df.shape[1], filename)
    return df


def validate_columns(df, required, kind):
    """Raise DataValidationError if any required column is missing."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(
            f"Missing required {kind} column(s): {', '.join(missing)}. "
            f"Required columns are: {', '.join(required)}."
        )


def _normalise_platform(series):
    cleaned = series.fillna("unknown").astype(str).str.strip().str.lower()
    return cleaned.map(lambda value: config.PLATFORM_ALIASES.get(value, value.title()))


def prepare_posts(raw):
    """Validate, clean and enrich a posts DataFrame. Returns (clean_df, report)."""
    validate_columns(raw, config.REQUIRED_POST_COLUMNS, "post")
    report = {"rows_received": int(len(raw))}
    df = raw.copy()

    # 1. Duplicate records
    before = len(df)
    df = df.drop_duplicates()
    report["exact_duplicates_removed"] = before - len(df)
    if "post_id" in df.columns:
        df["post_id"] = df["post_id"].astype(str)
        before = len(df)
        df = df.drop_duplicates(subset=["post_id"], keep="first")
        report["duplicate_post_ids_removed"] = before - len(df)
    else:
        df["post_id"] = [f"POST{i:05d}" for i in range(len(df))]

    # 2. Platform normalisation
    df["platform"] = _normalise_platform(df["platform"])

    # 3. Dates: rows whose date cannot be parsed are unusable for time analysis
    df["post_date"] = pd.to_datetime(df["post_date"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["post_date"]).copy()
    report["invalid_dates_removed"] = before - len(df)

    # 4. Caption length from text (if caption column exists)
    if "caption" in df.columns:
        df["caption_length"] = df["caption"].fillna("").astype(str).str.len()

    # 5. Numeric coercion, negative-value repair and missing-value imputation
    negatives, missing_total = 0, 0
    for col in config.NUMERIC_POST_COLUMNS:
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        mask = df[col] < 0
        negatives += int(mask.sum())
        df.loc[mask, col] = np.nan
        missing_total += int(df[col].isna().sum())
        # Impute with the per-platform median, then the global median, then 0.
        df[col] = df.groupby("platform")[col].transform(lambda s: s.fillna(s.median()))
        df[col] = df[col].fillna(df[col].median()).fillna(0)
    report["negative_values_nullified"] = negatives
    report["missing_values_imputed"] = missing_total
    df["followers"] = df["followers"].clip(lower=1)

    # 6. Categorical columns
    for col, default in config.CATEGORICAL_POST_COLUMNS.items():
        if col in df.columns:
            df[col] = df[col].fillna(default).astype(str).str.strip().replace("", default)
        else:
            df[col] = default

    # 7. Posting hour and weekday
    if "post_hour" in df.columns:
        df["post_hour"] = pd.to_numeric(df["post_hour"], errors="coerce").clip(0, 23)
    else:
        df["post_hour"] = df["post_date"].dt.hour
    df["post_hour"] = df["post_hour"].fillna(df["post_hour"].median()).fillna(12).round().astype(int)
    report["post_time_available"] = bool((df["post_date"].dt.hour != 0).any() or "post_hour" in raw.columns)
    df["day_of_week"] = df["post_date"].dt.day_name()

    # 8. Optional columns that are absent get safe defaults
    if "hashtags" not in df.columns:
        df["hashtags"] = 0
    if "caption_length" not in df.columns:
        df["caption_length"] = 0
    if "views" not in df.columns:
        df["views"] = np.nan

    # 9. Derived metrics
    df["total_interactions"] = df[["likes", "comments", "shares"]].sum(axis=1)
    df["engagement_rate"] = (df["total_interactions"] / df["followers"] * 100).round(4)

    df = df.sort_values("post_date").reset_index(drop=True)
    report["rows_clean"] = int(len(df))
    logger.info("Prepared posts: %s", report)
    return df.reindex(columns=config.POST_COLUMNS), report


def prepare_comments(raw):
    """Validate and clean a comments DataFrame. Returns (clean_df, report)."""
    validate_columns(raw, config.REQUIRED_COMMENT_COLUMNS, "comment")
    report = {"rows_received": int(len(raw))}
    df = raw.copy()

    before = len(df)
    df = df.drop_duplicates()
    report["exact_duplicates_removed"] = before - len(df)

    df["platform"] = _normalise_platform(df["platform"])
    df["comment_text"] = df["comment_text"].fillna("").astype(str).str.strip()
    before = len(df)
    df = df[df["comment_text"].str.len() > 0].copy()
    report["empty_comments_removed"] = before - len(df)

    if "post_id" not in df.columns:
        df["post_id"] = None
    if "comment_date" in df.columns:
        df["comment_date"] = pd.to_datetime(df["comment_date"], errors="coerce")
    else:
        df["comment_date"] = pd.NaT

    df = df.reset_index(drop=True)
    report["rows_clean"] = int(len(df))
    logger.info("Prepared comments: %s", report)
    return df.reindex(columns=["platform", "post_id", "comment_date", "comment_text"]), report
