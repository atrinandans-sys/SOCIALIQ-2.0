"""Phase 4: scoped analytics and deterministic, read-only data assistant."""
import pandas as pd
from backend import analytics


def scope_data(posts, comments, platforms, start, end, content_types):
    dates = pd.to_datetime(posts['post_date'], errors='coerce').dt.date
    scoped = posts.loc[posts.platform.isin(platforms) & posts.content_type.isin(content_types)
                       & dates.between(start, end)].copy()
    # Match on both keys, never assume independently selected datasets correspond.
    if comments is None:
        return scoped, None
    keys = scoped[['platform', 'post_id']].drop_duplicates().dropna()
    return scoped, comments.dropna(subset=['platform','post_id']).merge(keys, on=['platform','post_id'], how='inner')


def summarize(posts):
    k = analytics.compute_kpis(posts)
    platform = posts.groupby('platform', as_index=False).agg(posts=('post_id','size'), interactions=('total_interactions','sum'), avg_engagement_pct=('engagement_rate','mean'))
    content = posts.groupby('content_type', as_index=False).agg(posts=('post_id','size'), interactions=('total_interactions','sum'), avg_engagement_pct=('engagement_rate','mean'))
    daily = posts.assign(date=pd.to_datetime(posts.post_date).dt.normalize()).groupby(['date','platform'], as_index=False).agg(interactions=('total_interactions','sum'), posts=('post_id','size'))
    slots = posts.groupby(['day_of_week','post_hour'], as_index=False).agg(posts=('post_id','size'), avg_engagement_pct=('engagement_rate','mean'))
    slots = slots[slots.posts >= 4].sort_values('avg_engagement_pct',ascending=False)
    return k, platform, content, daily, slots


def insights(posts):
    if posts.empty: return ['No posts match the selected filters.']
    k, p, c, _, slots = summarize(posts)
    lead = p.sort_values('interactions',ascending=False).iloc[0]
    result = [f"{lead.platform} leads in recorded interactions ({lead.interactions:,.0f})."]
    eligible = c[c.posts >= 4].sort_values('avg_engagement_pct',ascending=False)
    if not eligible.empty:
        r = eligible.iloc[0]
        result.append(f"{r.content_type} has the highest mean engagement among content types with at least four posts ({r.avg_engagement_pct:.2f}%, n={r.posts}).")
    if not slots.empty:
        r = slots.iloc[0]
        result.append(f"Highest observed mean engagement slot: {r.day_of_week} at {int(r.post_hour):02d}:00 ({r.avg_engagement_pct:.2f}%, n={r.posts}). Dataset time zone may be unknown.")
    return result


def answer(question, posts, comments=None):
    """Return grounded text and an evidence table; no SQL, code execution or LLM."""
    import re
    q = question.lower().strip()
    if not q: return 'Enter a question.', None
    if posts.empty: return 'No posts match the selected filters.', None
    named = [p for p in ['Instagram','Facebook','YouTube'] if p.lower() in q]
    if named:
        posts = posts[posts.platform.isin(named)]
        if comments is not None: comments = comments[comments.platform.isin(named)]
        if posts.empty: return 'No matching platform records in this scope.', None
    k,p,c,d,slots = summarize(posts)
    if re.search(r'\b(sentiment|positive|negative|neutral)\b',q):
        if comments is None or comments.empty: return 'No linked comments in this scope.', None
        from backend.sentiment import analyze_comments, sentiment_distribution
        table = sentiment_distribution(analyze_comments(comments))
        return f'Lexicon/TextBlob sentiment estimates for {len(comments):,} linked comment records (not transformer results).', table
    if re.search(r'\b(time|hour|slot|day)\b',q) and re.search(r'\b(best|posting|top)\b',q):
        return ('Highest observed mean engagement slots (minimum 4 posts; not causal or a guarantee). Time zone may be unknown.', slots.head(10))
    if re.search(r'\b(top|best|highest)\b',q) and re.search(r'\b(posts?|videos?)\b',q):
        metric = 'total_interactions' if 'interaction' in q else 'engagement_rate'
        return f'Top 10 posts ranked by {metric}.', posts.sort_values(metric,ascending=False)[['platform','post_id','post_date',metric]].head(10)
    if re.search(r'\b(content|format|formats)\b',q):
        return 'Content performance by mean post engagement; small groups may be unreliable.', c.sort_values('avg_engagement_pct',ascending=False)
    if re.search(r'\b(trend|daily|timeline)\b',q):
        return 'Recorded interactions grouped by post date and platform, not future predictions.', d
    if re.search(r'\b(platforms?|compare|comparison)\b',q) or (named and re.search(r'\b(best|performance|engagement)\b',q)):
        return 'Platform comparison: average engagement is the mean of per-post rates.', p.sort_values('interactions',ascending=False)
    if re.search(r'\b(summary|overview|total|how many|engagement|interactions|likes|shares|comments|posts)\b',q):
        return f"Selected records: {k['total_posts']:,} posts; {k['total_interactions']:,.0f} recorded interactions; mean engagement {k['avg_engagement_rate']:.2f}%; {k['total_likes']:,.0f} likes, {k['total_comments']:,.0f} reported comments, {k['total_shares']:,.0f} shares. Linked comment rows: {len(comments):,}." if comments is not None else f"Selected records: {k['total_posts']:,} posts; {k['total_interactions']:,.0f} recorded interactions; mean engagement {k['avg_engagement_rate']:.2f}%. No comment dataset selected.", None
    return 'Unsupported question. Try a summary, platform comparison, top posts, content performance, best posting time, daily trend or comment sentiment.', None
