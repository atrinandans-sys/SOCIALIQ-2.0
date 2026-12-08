"""SOCIALIQ entry point.

Run with:  streamlit run app.py
"""
import streamlit as st

from auth import configured_password_hash, verify_password
import config
from database.db_manager import init_db, list_datasets, load_comments, load_posts
from frontend import pages
from frontend.theme import apply_theme
from utils.helpers import SocialIQError, get_logger

logger = get_logger("app")

st.set_page_config(page_title=f"{config.APP_NAME} | {config.TAGLINE}", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner=False)
def _bootstrap():
    init_db()
    return True


@st.cache_data(show_spinner=False)
def cached_posts(dataset_id):
    return load_posts(dataset_id)


@st.cache_data(show_spinner=False)
def cached_comments(dataset_id):
    return load_comments(dataset_id)


def _apply_pending_selection():
    """Activate a dataset saved in the previous run (must run before sidebar widgets)."""
    for kind in ("posts", "comments"):
        pending = f"pending_active_{kind}"
        if pending in st.session_state:
            st.session_state[f"active_{kind}"] = st.session_state.pop(pending)


def _dataset_selector(label, kind, key):
    datasets = list_datasets(kind)
    if datasets.empty:
        st.sidebar.caption(f"No {kind} dataset loaded.")
        return None
    labels = {
        int(row["dataset_id"]): f"#{int(row['dataset_id'])} · {row['name']} ({int(row['row_count'])} rows)"
        for _, row in datasets.iterrows()
    }
    return st.sidebar.selectbox(label, list(labels), format_func=lambda i: labels[i], key=key)


def _render_login():
    """Password gate shown before database initialization or dashboard rendering."""
    try:
        secrets_config = st.secrets
    except Exception:
        secrets_config = None
    password_hash = configured_password_hash(secrets_config)
    st.markdown("<style>.block-container {max-width: 760px; padding-top: 7vh;}</style>", unsafe_allow_html=True)
    st.title("🔐 SOCIALIQ Secure Login")
    st.caption("This dashboard is private. Enter your password to continue.")
    if not password_hash or password_hash == "PASTE_GENERATED_HASH_HERE":
        st.error("Login is not configured. Follow the README section ‘Secure dashboard password’.")
        st.info("Generate a password hash with: python scripts/generate_password_hash.py")
        st.stop()
    with st.form("socialiq_login", clear_on_submit=True):
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Unlock dashboard", type="primary", use_container_width=True)
    if submitted:
        if verify_password(password, password_hash):
            st.session_state["socialiq_authenticated"] = True
            st.session_state.pop("socialiq_login_error", None)
            st.rerun()
        else:
            st.session_state["socialiq_login_error"] = True
    if st.session_state.get("socialiq_login_error"):
        st.error("Incorrect password. Access denied.")


def main():
    # Fail closed: no database or dashboard code executes before authentication.
    if not st.session_state.get("socialiq_authenticated", False):
        _render_login()
        return

    _bootstrap()
    _apply_pending_selection()

    with st.sidebar:
        st.markdown(f"## 📊 {config.APP_NAME}")
        st.caption(config.TAGLINE)
        if st.button("🔒 Lock / Log out", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        st.divider()
        st.radio("Theme", ["Dark", "Light"], horizontal=True, key="theme")
        page = st.radio("Navigate", pages.PAGE_NAMES, key="page")
        st.divider()
        st.markdown("**Active datasets**")
        posts_id = _dataset_selector("Posts dataset", "posts", "active_posts")
        comments_id = _dataset_selector("Comments dataset (optional)", "comments", "active_comments")

    apply_theme(st.session_state.get("theme", "Dark"))

    if "flash" in st.session_state and page != pages.DATA_PAGE:
        st.session_state.pop("flash", None)

    try:
        if page == pages.DATA_PAGE:
            pages.render_data_management()
        elif posts_id is None:
            pages.render_welcome()
        else:
            posts = cached_posts(posts_id)
            comments = cached_comments(comments_id) if comments_id is not None else None
            pages.route(page, posts, comments, posts_id, comments_id)
    except SocialIQError as exc:
        st.error(f"⚠️ {exc}")
    except Exception as exc:  # last-resort guard so the dashboard never crashes silently
        logger.exception("Unhandled error on page %s", page)
        st.error("An unexpected error occurred. Details were written to logs/socialiq.log.")
        with st.expander("Technical details"):
            st.code(str(exc))


main()
