"""Shared utilities: logging, custom exceptions and formatting helpers."""
import logging

from config import LOG_DIR


def get_logger(name: str = "socialiq") -> logging.Logger:
    """Return a logger that writes to logs/socialiq.log and the console."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        file_handler = logging.FileHandler(LOG_DIR / "socialiq.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
        logger.propagate = False
    return logger


class SocialIQError(Exception):
    """Base class for errors that are safe to show to the user."""


class DataValidationError(SocialIQError):
    """An uploaded dataset failed validation."""


class DatabaseError(SocialIQError):
    """A SQLite operation failed."""


class ModelError(SocialIQError):
    """A machine-learning step could not be completed."""


class CredentialError(SocialIQError):
    """An official API was requested without credentials."""


def fmt_int(value) -> str:
    """Format a number as an integer with thousands separators."""
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return "-"


def fmt_pct(value, digits: int = 2) -> str:
    """Format a number as a percentage string."""
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "-"


def round_numeric(df, digits: int = 2):
    """Round only the numeric columns of a DataFrame (safe with datetime/period columns)."""
    numeric_cols = df.select_dtypes("number").columns
    return df.assign(**{col: df[col].round(digits) for col in numeric_cols})
