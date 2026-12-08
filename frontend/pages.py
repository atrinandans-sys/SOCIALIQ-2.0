"""Streamlit page renderers for every SOCIALIQ dashboard section."""
import matplotlib

matplotlib.use("Agg")  # headless rendering for st.pyplot

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402
from backend import analytics, recommender, sentiment, social_api, data_quality  # noqa: E402
from backend.data_loader import prepare_comments, prepare_posts, read_dataset  # noqa: E402
from database import db_manager  # noqa: E402
from frontend import nlp_page, advanced_ml_page, portfolio_page
from frontend.theme import (  # noqa: E402
    PLATFORM_COLORS, SENTIMENT_COLORS, get_theme_name, kpi_card,
    recommendation_card, section_header, style_fig,
)
from ml import models as ml  # noqa: E402
from utils.helpers import DataValidationError, SocialIQError, fmt_int, fmt_pct, get_logger  # noqa: E402

logger = get_logger("pages")

DATA_PAGE = "📂 Data Management"
PAGE_NAMES = [
    DATA_PAGE,
    "🏠 Home Dashboard",
    "⚖️ Platform Comparison",
    "📈 Engagement Analytics",
    "👥 Audience Insights",
    "💬 Sentiment Analysis",
    "🤖 ML Prediction",
    "💡 AI Recommendations",
    "🧠 NLP Intelligence",
    "🔬 Advanced ML & Forecasting",
    "📊 Intelligence Workspace",
]


# ---------------------------------------------------------------- cached work
@st.cache_data(show_spinner="Training Random Forest and Linear Regression models...")
def _train(posts):
    return ml.train_engagement_models(posts)


@st.cache_data(show_spinner="Clustering audience segments with K-Means...")
def _cluster(posts, k):
    return ml.cluster_audience(posts, k=k)


@st.cache_data(show_spinner="Analysing comment sentiment...")
def _score_comments(comments):
    return sentiment.analyze_comments(comments)


def _theme_text_color():
    return "#E2E8F0" if get_theme_name() == "Dark" else "#0F172A"


def _style_matplotlib(fig, ax):
    color = _theme_text_color()
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.title.set_color(color)
    ax.tick_params(colors=color)
    for spine in ax.spines.values():
        spine.set_color(color)


def _activate(kind, dataset_id, message):
    """Make a newly saved dataset active in the sidebar on the next run."""
    st.session_state[f"pending_active_{kind}"] = dataset_id
    st.session_state["flash"] = message
    st.cache_data.clear()
    st.rerun()


# ------------------------------------------------------------------ router
def route(page, posts, comments, posts_id, comments_id):
    """Render the selected dashboard page."""
    if page == PAGE_NAMES[1]:
        render_home(posts, comments, posts_id)
    elif page == PAGE_NAMES[2]:
        render_platform_comparison(posts)
    elif page == PAGE_NAMES[3]:
        render_engagement(posts)
    elif page == PAGE_NAMES[4]:
        render_audience(posts)
    elif page == PAGE_NAMES[5]:
        render_sentiment(comments)
    elif page == PAGE_NAMES[6]:
        render_ml(posts, posts_id)
    elif page == PAGE_NAMES[7]:
        render_recommendations(posts, comments, posts_id)
    elif page == PAGE_NAMES[8]:
        nlp_page.render(comments, comments_id)
    elif page == PAGE_NAMES[9]:
        advanced_ml_page.render(posts, posts_id)
    elif page == PAGE_NAMES[10]:
        portfolio_page.render(posts, comments, posts_id, comments_id)
    else:
        render_data_management()


def render_welcome():
    section_header(
        "Welcome to SOCIALIQ",
        "No dataset is active yet. Open 📂 Data Management to upload your export or load the synthetic sample.",
    )
    features = [
        ("📥 Data Pipeline", "Upload CSV or Excel files, validate columns, remove duplicates, impute missing values and store everything in SQLite."),
        ("🔮 Machine Learning", "Random Forest and Linear Regression predict engagement; K-Means segments your audience."),
        ("💡 AI Guidance", "Best posting times, high-performing categories and prioritised, actionable recommendations."),
    ]
    cols = st.columns(3)
    for col, (title, text) in zip(cols, features):
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{title}</div>'
                f'<div class="section-sub" style="margin-top:10px">{text}</div></div>',
                unsafe_allow_html=True,
            )


# ------------------------------------------------------------- data management
def render_data_management():
    section_header(
        "Data Management",
        "Upload Instagram, YouTube or Facebook exports, validate and clean them, and store them in SQLite.",
    )
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    tab_upload, tab_sample, tab_portfolio, tab_library = st.tabs(["⬆️ Upload & validate", "🧪 Sample data", "📊 Portfolio data & quality", "🗄️ Dataset library"])
    with tab_upload:
        _upload_panel()
    with tab_sample:
        _sample_panel()
    with tab_portfolio:
        _portfolio_panel()
    with tab_library:
        _library_panel()


def _portfolio_panel():
    st.markdown("### Combined portfolio dataset")
    extended = data_quality.extended_data_available()
    if extended:
        st.info("Combines the synthetic sample with the supplied 2026 CSVs. The origin of the additional CSVs is unverified. Do not describe this as verified live social media data.")
    else:
        st.info("Synthetic demonstration data only. The optional private 2026 CSV pair is not present.")
    if st.button("Audit and load combined data", type="primary"):
        try:
            posts, comments, reports = data_quality.load_portfolio_data()
            linkage = data_quality.audit_linkage(posts, comments)
            post_id, comment_id = db_manager.save_dataset_pair(
                ("Portfolio demo (sample + unverified CSV)" if extended else "Synthetic portfolio demo"), "portfolio_demo", posts, comments)
        except SocialIQError as exc:
            st.error(str(exc))
            return
        st.session_state["portfolio_audit"] = {"reports": reports, "linkage": linkage,
                                                   "posts_id": post_id, "comments_id": comment_id}
        st.session_state["pending_active_posts"] = post_id
        _activate("comments", comment_id, "Combined datasets saved and selected. Originals remain unchanged.")
    audit = st.session_state.get("portfolio_audit")
    if audit:
        st.caption(f"Audit of datasets #{audit['posts_id']} and #{audit['comments_id']}")
        cols = st.columns(3)
        cols[0].metric("Clean posts", audit['reports']['posts']['rows_clean'])
        cols[1].metric("Clean comments", audit['reports']['comments']['rows_clean'])
        cols[2].metric("Comment linkage", f"{audit['linkage']['linkage_pct']}%")
        for kind, report in audit['reports'].items():
            st.markdown(f"**{kind.title()} preprocessing**")
            st.dataframe(pd.DataFrame([{"check": k, "value": str(v)} for k, v in report.items()]), hide_index=True)
        st.markdown("**Comment-to-post linkage**")
        st.json(audit['linkage'])
        st.caption("Unmatched comments are retained for independent sentiment analysis. Repeated imports create new dataset snapshots.")


def _upload_panel():
    st.markdown(
        "**Posts file** – required: `platform, post_date, likes, comments, shares, followers`. "
        "Optional: `post_id, views, content_type, category, caption (or caption_length), hashtags, post_hour`. "
        "Use `YYYY-MM-DD HH:MM` for `post_date` so posting times can be analysed."
    )
    st.markdown("**Comments file** – required: `platform, comment_text`. Optional: `post_id, comment_date`.")
    kind = st.radio("Dataset type", ["Posts", "Comments"], horizontal=True, key="upload_kind")
    file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx", "xls"], key="upload_file")
    name = st.text_input("Dataset name", value=file.name if file else "", key="upload_name")
    if st.button("✅ Validate, clean & save", type="primary", disabled=file is None):
        try:
            raw = read_dataset(file, file.name)
            if kind == "Posts":
                df, report = prepare_posts(raw)
                dataset_id = db_manager.save_dataset(name or file.name, "posts", "upload", df)
                kind_key = "posts"
            else:
                df, report = prepare_comments(raw)
                dataset_id = db_manager.save_dataset(name or file.name, "comments", "upload", df)
                kind_key = "comments"
        except SocialIQError as exc:
            st.error(f"Validation failed: {exc}")
            return
        st.session_state["last_report"] = report
        _activate(kind_key, dataset_id, f"Saved dataset #{dataset_id} with {len(df):,} clean rows.")

    if "last_report" in st.session_state:
        st.markdown("**Latest preprocessing report**")
        report = st.session_state["last_report"]
        rows = [{"check": key.replace("_", " ").capitalize(), "value": str(value)} for key, value in report.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def _sample_panel():
    st.info(
        "The sample datasets are SYNTHETIC. They are generated by scripts/generate_sample_data.py "
        "with a fixed random seed for demonstration only. They are not real social media data."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Load sample posts"):
            _load_sample("posts")
    with c2:
        if st.button("Load sample comments"):
            _load_sample("comments")


def _load_sample(kind):
    filename = "posts_sample.csv" if kind == "posts" else "comments_sample.csv"
    path = config.SAMPLE_DIR / filename
    try:
        if not path.exists():
            raise DataValidationError(f"Sample file not found at {path}. Run: python scripts/generate_sample_data.py")
        raw = read_dataset(path, filename)
        if kind == "posts":
            df, report = prepare_posts(raw)
        else:
            df, report = prepare_comments(raw)
        dataset_id = db_manager.save_dataset(f"SAMPLE {kind} (synthetic)", kind, "sample", df)
    except SocialIQError as exc:
        st.error(str(exc))
        return
    st.session_state["last_report"] = report
    _activate(kind, dataset_id, f"Synthetic sample {kind} loaded as dataset #{dataset_id}.")


def _library_panel():
    datasets = db_manager.list_datasets()
    if datasets.empty:
        st.info("No datasets are stored yet.")
        return
    st.dataframe(datasets, hide_index=True)
    labels = {int(row["dataset_id"]): f"#{int(row['dataset_id'])} – {row['name']}" for _, row in datasets.iterrows()}
    target = st.selectbox("Select a dataset to delete", list(labels), format_func=lambda i: labels[i])
    if st.button("🗑️ Delete selected dataset"):
        db_manager.delete_dataset(target)
        st.cache_data.clear()
        st.session_state["flash"] = f"Deleted dataset #{target}."
        st.rerun()


# ------------------------------------------------------------------ home
def render_home(posts, comments, posts_id):
    kpi = analytics.compute_kpis(posts)
    section_header(
        "Home Dashboard",
        f"{fmt_int(kpi['total_posts'])} posts across {kpi['platforms']} platform(s) · dataset #{posts_id}",
    )
    row1 = st.columns(4)
    with row1[0]:
        kpi_card("Total posts", fmt_int(kpi["total_posts"]), icon="📝")
    with row1[1]:
        kpi_card("Total interactions", fmt_int(kpi["total_interactions"]), icon="💬")
    with row1[2]:
        kpi_card("Avg engagement rate", fmt_pct(kpi["avg_engagement_rate"]), icon="⚡")
    with row1[3]:
        kpi_card("Followers (latest)", fmt_int(kpi["latest_followers"]), icon="👥")

    has_comments = comments is not None and not comments.empty
    scored = _score_comments(comments) if has_comments else None
    row2 = st.columns(4)
    with row2[0]:
        kpi_card("Total likes", fmt_int(kpi["total_likes"]), icon="❤️")
    with row2[1]:
        kpi_card("Total comments", fmt_int(kpi["total_comments"]), icon="🗨️")
    with row2[2]:
        kpi_card("Total shares", fmt_int(kpi["total_shares"]), icon="🔁")
    with row2[3]:
        if has_comments:
            kpi_card("Avg sentiment", f"{scored['sentiment_score'].mean():+.2f}", icon="🙂")
        else:
            kpi_card("Avg sentiment", "—", delta="load a comments dataset", icon="🙂")

    left, right = st.columns([3, 2])
    with left:
        trend = analytics.interactions_trend(posts, "M")
        fig = px.area(trend, x="period", y="total_interactions", color="platform",
                      color_discrete_map=PLATFORM_COLORS, title="Monthly interactions by platform")
        st.plotly_chart(style_fig(fig))
    with right:
        share = posts.groupby("platform").size().reset_index(name="posts")
        fig = px.pie(share, names="platform", values="posts", hole=0.55,
                     color="platform", color_discrete_map=PLATFORM_COLORS, title="Post share by platform")
        st.plotly_chart(style_fig(fig))

    with st.expander("🔌 Official API connections (optional)"):
        _render_api_status()


def _render_api_status():
    status = social_api.credential_status()
    for platform, configured in status.items():
        state = "credentials detected" if configured else "not configured (upload exports instead)"
        st.write(f"**{platform}** – {state}")
    if any(status.values()) and st.button("Fetch live account statistics"):
        rows = []
        for platform, configured in status.items():
            if not configured:
                continue
            try:
                rows.append(social_api.fetch_account_stats(platform))
            except SocialIQError as exc:
                st.warning(f"{platform}: {exc}")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Live data is requested only with your own official API credentials. "
        "Post-level analysis uses your uploaded datasets."
    )


# ----------------------------------------------------------- platform comparison
def render_platform_comparison(posts):
    section_header("Platform Comparison", "Instagram, YouTube and Facebook side by side.")
    comp = analytics.platform_comparison(posts)
    best = comp.sort_values("avg_engagement_rate", ascending=False).iloc[0]
    c = st.columns(3)
    with c[0]:
        kpi_card("Top platform (engagement)", best["platform"],
                 delta=f"{best['avg_engagement_rate']:.2f}% average ER", icon="🏆")
    with c[1]:
        kpi_card("Most interactions", comp.loc[comp["total_interactions"].idxmax(), "platform"], icon="💬")
    with c[2]:
        kpi_card("Most posts", comp.loc[comp["posts"].idxmax(), "platform"], icon="📝")

    st.dataframe(comp, hide_index=True)
    left, right = st.columns(2)
    with left:
        long = comp.melt(id_vars="platform", value_vars=["likes", "comments", "shares"],
                         var_name="metric", value_name="count")
        fig = px.bar(long, x="platform", y="count", color="metric", barmode="group",
                     title="Likes, comments and shares")
        st.plotly_chart(style_fig(fig))
    with right:
        fig = px.bar(comp, x="platform", y="avg_engagement_rate", color="platform",
                     color_discrete_map=PLATFORM_COLORS, title="Average engagement rate (%)")
        st.plotly_chart(style_fig(fig))

    content = analytics.content_performance(posts, "content_type")
    fig = px.bar(content, x="content_type", y="avg_engagement_rate", color="avg_engagement_rate",
                 color_continuous_scale="Viridis", title="Engagement rate by content format (%)")
    st.plotly_chart(style_fig(fig))

    matrix = posts.pivot_table(index="platform", columns="content_type", values="engagement_rate", aggfunc="mean").round(2)
    fig = px.imshow(matrix, text_auto=".2f", color_continuous_scale="Blues", aspect="auto",
                    title="Platform × format heatmap (average ER %)")
    st.plotly_chart(style_fig(fig))


# ----------------------------------------------------------- engagement analytics
def render_engagement(posts):
    section_header("Engagement Analytics",
                   "Filter by platform and date range to explore trends, follower growth, top posts and correlations.")
    platforms = sorted(posts["platform"].unique().tolist())
    lo, hi = posts["post_date"].min().date(), posts["post_date"].max().date()
    c1, c2 = st.columns(2)
    with c1:
        chosen = st.multiselect("Platforms", platforms, default=platforms)
    with c2:
        rng = st.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)
    start, end = rng if isinstance(rng, (list, tuple)) and len(rng) == 2 else (lo, hi)

    view = posts[posts["platform"].isin(chosen) & posts["post_date"].dt.date.between(start, end)]
    if view.empty:
        st.warning("No posts match the selected filters.")
        return

    kpi = analytics.compute_kpis(view)
    k = st.columns(4)
    with k[0]:
        kpi_card("Posts in view", fmt_int(kpi["total_posts"]), icon="📝")
    with k[1]:
        kpi_card("Likes", fmt_int(kpi["total_likes"]), icon="❤️")
    with k[2]:
        kpi_card("Comments + shares", fmt_int(kpi["total_comments"] + kpi["total_shares"]), icon="🔁")
    with k[3]:
        kpi_card("Avg engagement rate", fmt_pct(kpi["avg_engagement_rate"]), icon="⚡")

    tab_trend, tab_growth, tab_top, tab_corr = st.tabs(
        ["📈 Trends", "🌱 Follower growth", "🏅 Top posts", "🔗 Correlations"])

    with tab_trend:
        trend = analytics.interactions_trend(view, "M")
        fig = px.line(trend, x="period", y="avg_engagement_rate", color="platform", markers=True,
                      color_discrete_map=PLATFORM_COLORS, title="Average engagement rate over time (%)")
        st.plotly_chart(style_fig(fig))
        heat = analytics.engagement_heatmap(view)
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="Turbo",
                        labels=dict(x="Hour of day", y="Weekday", color="ER %"),
                        title="When do posts perform best? (average ER % by weekday and hour)")
        st.plotly_chart(style_fig(fig, height=420))

    with tab_growth:
        growth = analytics.follower_growth(view, "M")
        fig = px.line(growth, x="period", y="followers", color="platform", markers=True,
                      color_discrete_map=PLATFORM_COLORS, title="Follower growth (month-end)")
        st.plotly_chart(style_fig(fig))
        st.dataframe(growth, hide_index=True)

    with tab_top:
        c_n, c_by = st.columns(2)
        with c_n:
            n = st.slider("Number of posts", 5, 25, 10)
        with c_by:
            by = st.selectbox("Rank by", ["engagement_rate", "likes", "comments", "shares"])
        st.dataframe(analytics.top_posts(view, n, by), hide_index=True)

    with tab_corr:
        corr = analytics.correlation_matrix(view)
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(corr.index)
        for i in range(len(corr.index)):
            for j in range(len(corr.columns)):
                value = corr.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(value) > 0.5 else "black")
        fig.colorbar(image, ax=ax, fraction=0.046)
        ax.set_title("Pearson correlation matrix")
        _style_matplotlib(fig, ax)
        st.pyplot(fig)
        plt.close(fig)


# ----------------------------------------------------------- audience insights
def render_audience(posts):
    section_header(
        "Audience Insights",
        "K-Means clustering groups posts by audience response: likes, comments, shares, engagement, timing and reach.",
    )
    auto = st.checkbox("Select k automatically with the silhouette score", value=True)
    k = None if auto else st.slider("Number of segments (k)", 2, 6, 4)
    try:
        result = _cluster(posts, k)
    except SocialIQError as exc:
        st.warning(str(exc))
        return

    summary, evaluation, assigned = result["summary"], result["evaluation"], result["assignments"]
    best = summary.iloc[-1]
    c = st.columns(3)
    with c[0]:
        kpi_card("Segments (k)", result["k"], icon="🧩")
    with c[1]:
        kpi_card("Highest-value segment", best["segment"],
                 delta=f"{best['avg_engagement_rate']:.2f}% average ER", icon="⭐")
    with c[2]:
        kpi_card("Best silhouette score", f"{evaluation['silhouette'].max():.3f}", icon="📐")

    left, right = st.columns(2)
    with left:
        fig = px.line(evaluation, x="k", y="inertia", markers=True, title="Elbow method (inertia by k)")
        st.plotly_chart(style_fig(fig))
    with right:
        fig = px.bar(evaluation, x="k", y="silhouette", title="Silhouette score by k (higher is better)")
        st.plotly_chart(style_fig(fig))

    fig = px.scatter(assigned, x="likes", y="engagement_rate", color="segment",
                     hover_data=["post_hour", "followers"], title="Audience segments: likes vs engagement rate (%)")
    st.plotly_chart(style_fig(fig, height=430))

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Segment profiles**")
        st.dataframe(summary, hide_index=True)
    with right:
        fig = px.pie(summary, names="segment", values="posts", hole=0.5, title="Share of posts per segment")
        st.plotly_chart(style_fig(fig))

    st.info(
        f"Posts in the '{best['segment']}' segment average {fmt_int(best['avg_likes'])} likes, "
        f"and they are typically published around {int(round(best['avg_post_hour'])):02d}:00. "
        "Use this profile to decide which content to repeat."
    )


# ------------------------------------------------------------- sentiment analysis
def render_sentiment(comments):
    section_header("Sentiment Analysis", "Classify comments as Positive, Neutral or Negative and track audience mood over time.")
    if comments is None or comments.empty:
        st.info("No comments dataset is active. Upload a comments file or load the sample comments in 📂 Data Management.")
        return

    scored = _score_comments(comments)
    dist = sentiment.sentiment_distribution(scored)
    share = dist.set_index("label")["percentage"]
    c = st.columns(4)
    with c[0]:
        kpi_card("Comments analysed", fmt_int(len(scored)), icon="🗨️")
    with c[1]:
        kpi_card("Positive", fmt_pct(share["Positive"]), icon="🙂")
    with c[2]:
        kpi_card("Neutral", fmt_pct(share["Neutral"]), icon="😐")
    with c[3]:
        kpi_card("Negative", fmt_pct(share["Negative"]), icon="🙁")

    left, right = st.columns(2)
    with left:
        fig = px.pie(dist, names="label", values="count", hole=0.55, color="label",
                     color_discrete_map=SENTIMENT_COLORS, title="Sentiment distribution")
        st.plotly_chart(style_fig(fig))
    with right:
        by_platform = sentiment.sentiment_by_platform(scored)
        long = by_platform.melt(id_vars="platform", var_name="sentiment", value_name="count")
        fig = px.bar(long, x="platform", y="count", color="sentiment", barmode="stack",
                     color_discrete_map=SENTIMENT_COLORS, title="Sentiment by platform")
        st.plotly_chart(style_fig(fig))

    trend = sentiment.sentiment_trend(scored, "W")
    if trend.empty:
        st.caption("Comment dates are missing, so the sentiment trend chart is unavailable.")
    else:
        fig = px.line(trend, x="period", y="avg_score", markers=True,
                      title="Weekly average sentiment score (−1 negative to +1 positive)")
        fig.add_hline(y=0, line_dash="dot", line_color="#94A3B8")
        st.plotly_chart(style_fig(fig))
        fig = px.area(trend.melt(id_vars="period", value_vars=["positive", "neutral", "negative"],
                                 var_name="sentiment", value_name="comments"),
                      x="period", y="comments", color="sentiment", color_discrete_map={
                          "positive": SENTIMENT_COLORS["Positive"],
                          "neutral": SENTIMENT_COLORS["Neutral"],
                          "negative": SENTIMENT_COLORS["Negative"]},
                      title="Weekly comment volume by sentiment")
        st.plotly_chart(style_fig(fig))

    left, right = st.columns(2)
    with left:
        words = sentiment.top_keywords(scored, "Positive", 10)
        if not words.empty:
            fig = px.bar(words.sort_values("count"), x="count", y="word", orientation="h",
                         color_discrete_sequence=[SENTIMENT_COLORS["Positive"]], title="Top positive keywords")
            st.plotly_chart(style_fig(fig))
    with right:
        words = sentiment.top_keywords(scored, "Negative", 10)
        if not words.empty:
            fig = px.bar(words.sort_values("count"), x="count", y="word", orientation="h",
                         color_discrete_sequence=[SENTIMENT_COLORS["Negative"]], title="Top negative keywords")
            st.plotly_chart(style_fig(fig))

    st.markdown("**Comment explorer**")
    chosen = st.multiselect("Show sentiment", config.SENTIMENT_LABELS, default=config.SENTIMENT_LABELS)
    explorer = scored[scored["sentiment_label"].isin(chosen)]
    st.dataframe(explorer[["platform", "post_id", "comment_text", "sentiment_label", "sentiment_score"]].head(300),
                 hide_index=True)


# ------------------------------------------------------------------- ML prediction
def render_ml(posts, dataset_id):
    section_header(
        "ML Prediction",
        "Random Forest and Linear Regression predict each post's engagement rate. "
        "Models are evaluated on a hold-out test set and with cross-validation.",
    )
    try:
        result = _train(posts)
    except SocialIQError as exc:
        st.warning(str(exc))
        return

    metrics = result["metrics"]
    best = metrics.sort_values("R2", ascending=False).iloc[0]
    c = st.columns(4)
    with c[0]:
        kpi_card("Best model (R²)", best["model"], icon="🏆")
    with c[1]:
        kpi_card("Best R²", f"{best['R2']:.3f}", icon="📊")
    with c[2]:
        kpi_card("Best RMSE (ER points)", f"{best['RMSE']:.3f}", icon="📉")
    with c[3]:
        kpi_card("Train / test rows", f"{result['train_size']} / {result['test_size']}", icon="🧪")
    st.dataframe(metrics, hide_index=True)

    melted = result["predictions"].melt(id_vars="actual", var_name="model", value_name="predicted")
    left, right = st.columns(2)
    with left:
        fig = px.scatter(melted, x="actual", y="predicted", color="model", opacity=0.6,
                         title="Actual vs predicted engagement rate (%)")
        limit = float(max(melted["actual"].max(), melted["predicted"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=limit, y1=limit,
                      line=dict(dash="dash", color="#94A3B8"))
        st.plotly_chart(style_fig(fig))
    with right:
        importance = result["feature_importance"].head(12).sort_values("importance")
        fig = px.bar(importance, x="importance", y="feature", orientation="h",
                     title="Random Forest feature importance")
        st.plotly_chart(style_fig(fig))

    if st.button("💾 Save model metrics to database"):
        db_manager.save_analysis(dataset_id, "ml_metrics", {"metrics": metrics.to_dict("records")})
        st.success("Metrics saved to the analysis_results table.")

    st.subheader("🔮 What-if engagement predictor")
    with st.form("scenario_form"):
        c1, c2, c3 = st.columns(3)
        platform = c1.selectbox("Platform", sorted(posts["platform"].unique().tolist()))
        content_type = c2.selectbox("Content type", sorted(posts["content_type"].unique().tolist()))
        category = c3.selectbox("Category", sorted(posts["category"].unique().tolist()))
        c4, c5, c6, c7 = st.columns(4)
        day = c4.selectbox("Day of week", config.DAY_ORDER, index=4)
        hour = c5.slider("Posting hour", 0, 23, 19)
        caption_length = c6.number_input("Caption length (chars)", min_value=0, max_value=2000, value=140)
        hashtags = c7.number_input("Hashtags", min_value=0, max_value=60, value=6)
        followers = st.number_input("Followers at posting time", min_value=1, max_value=100_000_000,
                                    value=max(1, int(posts["followers"].median())))
        submitted = st.form_submit_button("Predict engagement", type="primary")

    if submitted:
        scenario = {
            "platform": platform, "content_type": content_type, "category": category,
            "day_of_week": day, "post_hour": hour, "caption_length": caption_length,
            "hashtags": hashtags, "followers": followers,
        }
        predictions = ml.predict_engagement(result["models"], scenario)
        cols = st.columns(len(predictions))
        for col, (name, value) in zip(cols, predictions.items()):
            with col:
                kpi_card(f"{name}", fmt_pct(value), delta=f"≈ {fmt_int(value / 100 * followers)} interactions",
                         icon="🤖")


# ---------------------------------------------------------- AI recommendations
def render_recommendations(posts, comments, dataset_id):
    section_header(
        "AI Recommendations",
        "Data-driven guidance on when to post, what to create, how to write and how to respond to your audience.",
    )
    recs = recommender.generate_recommendations(posts, comments)
    slots = recommender.best_posting_times(posts, top_n=3)
    categories = recommender.category_ranking(posts, "category")
    formats = recommender.category_ranking(posts, "content_type")

    c = st.columns(3)
    with c[0]:
        if slots.empty:
            kpi_card("Best posting slot", "—", delta="not enough posts per slot", icon="⏰")
        else:
            best = slots.iloc[0]
            kpi_card("Best posting slot", f"{best['day_of_week']} {int(best['post_hour']):02d}:00",
                     delta=f"{best['avg_engagement_rate']:.2f}% average ER", icon="⏰")
    with c[1]:
        if categories.empty:
            kpi_card("Top category", "—", icon="🏷️")
        else:
            kpi_card("Top category", categories.iloc[0]["category"],
                     delta=f"{categories.iloc[0]['avg_engagement_rate']:.2f}% average ER", icon="🏷️")
    with c[2]:
        if formats.empty:
            kpi_card("Top format", "—", icon="🎬")
        else:
            kpi_card("Top format", formats.iloc[0]["content_type"],
                     delta=f"{formats.iloc[0]['avg_engagement_rate']:.2f}% average ER", icon="🎬")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Actionable recommendations")
        if not recs:
            st.info("Not enough data to generate recommendations yet.")
        for item in recs:
            recommendation_card(item)
    with right:
        st.subheader("Best posting times")
        if slots.empty:
            st.info(f"Each time slot needs at least {config.MIN_POSTS_PER_SLOT} posts to be ranked.")
        else:
            st.dataframe(slots, hide_index=True)
        heat = analytics.engagement_heatmap(posts)
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="Turbo",
                        labels=dict(x="Hour", y="Weekday", color="ER %"), title="Engagement heatmap (ER %)")
        st.plotly_chart(style_fig(fig, height=340))

    st.subheader("High-performing content categories")
    if not categories.empty:
        fig = px.bar(categories, x="category", y="avg_engagement_rate", color="avg_engagement_rate",
                     color_continuous_scale="Viridis", title="Average engagement rate by category (%)")
        st.plotly_chart(style_fig(fig))

    st.subheader("Content improvement suggestions")
    tips = recommender.content_improvement_tips(posts)
    if tips:
        for tip in tips:
            st.markdown(f"• {tip['text']}")
    else:
        st.caption("More caption and hashtag variety is needed before tips can be generated.")

    st.divider()
    export = pd.DataFrame(recs)
    col_dl, col_save = st.columns(2)
    with col_dl:
        st.download_button(
            "⬇️ Download recommendations (CSV)",
            data=export.to_csv(index=False).encode("utf-8") if not export.empty else "",
            file_name="socialiq_recommendations.csv",
            mime="text/csv",
            disabled=export.empty,
        )
    with col_save:
        if st.button("💾 Save recommendations to database", disabled=export.empty):
            db_manager.save_analysis(dataset_id, "recommendations", {"items": recs})
            st.success("Recommendations saved to the analysis_results table.")
