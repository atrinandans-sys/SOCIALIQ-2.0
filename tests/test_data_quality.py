import pytest
import pandas as pd
import config
from backend.data_quality import load_portfolio_data, audit_linkage, extended_data_available
from database import db_manager
from utils.helpers import DatabaseError


def test_combined_data_and_linkage():
    posts, comments, reports = load_portfolio_data()
    if extended_data_available():
        assert reports['posts']['rows_received'] == 2416
        assert reports['comments']['rows_received'] == 6200
        assert len(posts) == 2393
        assert len(comments) == 6198
    else:
        assert len(posts) > 0 and len(comments) > 0
        assert reports['posts']['rows_clean'] == len(posts)
        assert reports['comments']['rows_clean'] == len(comments)
    assert audit_linkage(posts, comments)['matched_comments'] == len(comments)


def test_pair_save_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DB_PATH', tmp_path / 'test.db')
    db_manager.init_db()
    posts, comments, _ = load_portfolio_data()
    p, c = db_manager.save_dataset_pair('test demo', 'portfolio_demo', posts, comments)
    assert len(db_manager.load_posts(p)) == len(posts)
    assert len(db_manager.load_comments(c)) == len(comments)
    with pytest.raises(DatabaseError):
        db_manager.save_dataset_pair('invalid', 'portfolio_demo', posts, comments.iloc[:0])
    assert len(db_manager.list_datasets()) == 2


def test_unmatched_and_missing_keys():
    posts = pd.DataFrame({'platform':['Instagram'], 'post_id':['a']})
    comments = pd.DataFrame({'platform':['Instagram','Facebook','Instagram'], 'post_id':['a','a',None]})
    result = audit_linkage(posts, comments)
    assert result['matched_comments'] == result['unmatched_comments'] == result['comments_without_link_key'] == 1
