"""Reproducible, offline data-quality audit for the bundled portfolio datasets."""
import pandas as pd
import config
from backend.data_loader import read_dataset, prepare_posts, prepare_comments
from utils.helpers import DataValidationError


def extended_data_available():
    return all((config.DATA_DIR / 'extended' / name).is_file() for name in (
        'socialiq_extra_posts_2026.csv', 'socialiq_extra_comments_2026.csv'))


def load_portfolio_data():
    """Combine the synthetic sample and supplied CSVs; provenance is not inferred."""
    sources = {
        'posts': [config.SAMPLE_DIR / 'posts_sample.csv', config.DATA_DIR / 'extended/socialiq_extra_posts_2026.csv'],
        'comments': [config.SAMPLE_DIR / 'comments_sample.csv', config.DATA_DIR / 'extended/socialiq_extra_comments_2026.csv'],
    }
    # Public builds ship synthetic samples only; use both extra files or neither.
    if not extended_data_available():
        sources = {kind: paths[:1] for kind, paths in sources.items()}
    clean, reports = {}, {}
    for kind, paths in sources.items():
        raw = pd.concat([read_dataset(p, p.name) for p in paths], ignore_index=True)
        # Reference sentiment labels are not input features or independent comment IDs.
        if kind == 'comments':
            raw = raw.drop(columns=['intended_sentiment'], errors='ignore')
        prepare = prepare_posts if kind == 'posts' else prepare_comments
        clean[kind], reports[kind] = prepare(raw)
        if clean[kind].empty:
            raise DataValidationError(f'No valid {kind} remain after preprocessing.')
    return clean['posts'], clean['comments'], reports


def audit_linkage(posts, comments):
    """Report linkage by platform and post ID, without silently dropping comments."""
    keys = ['platform', 'post_id']
    known = posts[keys].dropna().drop_duplicates()
    valid = comments[keys].dropna()
    valid = valid[valid['post_id'].astype(str).str.strip().ne('')]
    matched = valid.merge(known, on=keys, how='inner')
    total = len(comments)
    return {'comments_total': total, 'matched_comments': len(matched),
            'unmatched_comments': len(valid) - len(matched),
            'comments_without_link_key': total - len(valid),
            'linkage_pct': round(100 * len(matched) / total, 2) if total else 0.0}
