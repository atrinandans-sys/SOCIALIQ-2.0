"""SQLite persistence layer: datasets, processed records, comments and analysis results."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

import config
from utils.helpers import DatabaseError, get_logger

logger = get_logger("db")
_DATA_TABLES = {"posts", "comments"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('posts', 'comments')),
    source     TEXT NOT NULL,
    row_count  INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS posts (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id         INTEGER NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    platform           TEXT,
    post_id            TEXT,
    post_date          TEXT,
    post_hour          INTEGER,
    day_of_week        TEXT,
    content_type       TEXT,
    category           TEXT,
    caption_length     REAL,
    hashtags           REAL,
    likes              REAL,
    comments           REAL,
    shares             REAL,
    views              REAL,
    followers          REAL,
    total_interactions REAL,
    engagement_rate    REAL
);
CREATE TABLE IF NOT EXISTS comments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id      INTEGER NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    platform        TEXT,
    post_id         TEXT,
    comment_date    TEXT,
    comment_text    TEXT,
    sentiment_label TEXT,
    sentiment_score REAL
);
CREATE TABLE IF NOT EXISTS analysis_results (
    result_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id    INTEGER NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    analysis_type TEXT NOT NULL,
    payload       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_posts_dataset ON posts(dataset_id);
CREATE INDEX IF NOT EXISTS idx_comments_dataset ON comments(dataset_id);
CREATE INDEX IF NOT EXISTS idx_analysis_dataset ON analysis_results(dataset_id, analysis_type);
"""


@contextmanager
def get_connection():
    """Open a SQLite connection with foreign keys enabled; commit on success."""
    conn = None
    try:
        conn = sqlite3.connect(config.DB_PATH)
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        logger.exception("SQLite error")
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    except Exception:
        if conn is not None:
            conn.rollback()
        raise
    finally:
        if conn is not None:
            conn.close()


def init_db():
    """Create all tables and indexes if they do not exist."""
    with get_connection() as conn:
        conn.executescript(SCHEMA)
    logger.info("Database ready at %s", config.DB_PATH)


def _insert_dataset(conn, name, kind, source, df):
    if kind not in _DATA_TABLES:
        raise DatabaseError(f"Unknown dataset kind '{kind}'.")
    if df.empty:
        raise DatabaseError("Cannot save an empty cleaned dataset.")
    columns = config.POST_COLUMNS if kind == "posts" else config.COMMENT_COLUMNS
    out = df.reindex(columns=columns).copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    created = datetime.now().isoformat(timespec="seconds")
    cur = conn.execute(
        "INSERT INTO datasets (name, kind, source, row_count, created_at) VALUES (?, ?, ?, ?, ?)",
        (name, kind, source, len(out), created),
    )
    dataset_id = int(cur.lastrowid)
    # Use the caller's transaction; pandas.to_sql on sqlite can commit early.
    values = out.astype(object).where(pd.notna(out), None)
    placeholders = ", ".join(["?"] * (len(columns) + 1))
    conn.executemany(
        f"INSERT INTO {kind} (dataset_id, {', '.join(columns)}) VALUES ({placeholders})",
        ((dataset_id, *row) for row in values.itertuples(index=False, name=None)),
    )
    return dataset_id


def save_dataset(name, kind, source, df):
    """Persist a cleaned dataset in a single transaction."""
    with get_connection() as conn:
        return _insert_dataset(conn, name, kind, source, df)


def save_dataset_pair(name, source, posts, comments):
    """Save both datasets atomically, retaining all original datasets."""
    with get_connection() as conn:
        posts_id = _insert_dataset(conn, name + " posts", "posts", source, posts)
        comments_id = _insert_dataset(conn, name + " comments", "comments", source, comments)
        return posts_id, comments_id


def list_datasets(kind=None):
    """Return metadata for stored datasets, newest first."""
    sql = "SELECT dataset_id, name, kind, source, row_count, created_at FROM datasets"
    params = ()
    if kind:
        sql += " WHERE kind = ?"
        params = (kind,)
    sql += " ORDER BY dataset_id DESC"
    with get_connection() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def _read_table(table, dataset_id):
    if table not in _DATA_TABLES:
        raise DatabaseError(f"Unknown table '{table}'.")
    with get_connection() as conn:
        return pd.read_sql_query(
            f"SELECT * FROM {table} WHERE dataset_id = ? ORDER BY id",
            conn,
            params=(int(dataset_id),),
        )


def load_posts(dataset_id):
    """Load processed posts for a dataset with proper datetime types."""
    df = _read_table("posts", dataset_id)
    df["post_date"] = pd.to_datetime(df["post_date"], errors="coerce")
    return df.drop(columns=["id", "dataset_id"])


def load_comments(dataset_id):
    """Load comments for a dataset with proper datetime types."""
    df = _read_table("comments", dataset_id)
    df["comment_date"] = pd.to_datetime(df["comment_date"], errors="coerce")
    return df.drop(columns=["id", "dataset_id"])


def delete_dataset(dataset_id):
    """Delete a dataset; related rows are removed via ON DELETE CASCADE."""
    with get_connection() as conn:
        conn.execute("DELETE FROM datasets WHERE dataset_id = ?", (int(dataset_id),))
    logger.info("Deleted dataset #%s", dataset_id)


def save_analysis(dataset_id, analysis_type, payload):
    """Store a JSON-serialisable analytical result (metrics, recommendations...)."""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO analysis_results (dataset_id, analysis_type, payload, created_at) VALUES (?, ?, ?, ?)",
            (int(dataset_id), analysis_type, json.dumps(payload, default=str),
             datetime.now().isoformat(timespec="seconds")),
        )


def load_analysis(dataset_id, analysis_type):
    """Return the most recent stored result of a given type, or None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT payload, created_at FROM analysis_results "
            "WHERE dataset_id = ? AND analysis_type = ? ORDER BY result_id DESC LIMIT 1",
            (int(dataset_id), analysis_type),
        ).fetchone()
    if row is None:
        return None
    return {"payload": json.loads(row[0]), "created_at": row[1]}
