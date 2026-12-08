"""Executive workspace, data assistant and scoped report center."""
import pandas as pd
import plotly.express as px
import streamlit as st
from backend.portfolio import scope_data, summarize, insights, answer
from backend.reporting import excel_report, pdf_report
from frontend.theme import section_header, kpi_card, style_fig, PLATFORM_COLORS


def render(posts, comments, posts_id, comments_id):
    section_header('Intelligence Workspace', 'Explore, ask and export insights from your selected datasets.')
    valid = pd.to_datetime(posts.post_date, errors='coerce').dropna()
    if valid.empty:
        st.info('No dated posts available.'); return
    platforms=sorted(posts.platform.dropna().unique()); types=sorted(posts.content_type.dropna().unique())
    a,b,c=st.columns(3)
    with a: chosen=st.multiselect('Platforms',platforms,default=platforms,key=f'p4_platform_{posts_id}')
    with b: content=st.multiselect('Content types',types,default=types,key=f'p4_content_{posts_id}')
    with c: dates=st.date_input('Post date range',value=(valid.min().date(),valid.max().date()), min_value=valid.min().date(),max_value=valid.max().date(),key=f'p4_date_{posts_id}')
    if len(dates)!=2: st.info('Select both dates.'); return
    p,cm=scope_data(posts,comments,chosen,dates[0],dates[1],content)
    if p.empty: st.warning('No matching posts. Adjust filters.'); return
    scope={'Posts dataset':str(posts_id),'Comments dataset':str(comments_id) if comments_id is not None else 'None','Post dates':f'{dates[0]} to {dates[1]}','Platforms':', '.join(chosen),'Content types':', '.join(content),'Linked comment rows':str(len(cm)) if cm is not None else 'Not selected'}
    st.caption('Dataset snapshot • not live data • linked comments matched by platform and post ID, irrespective of comment date.')
    k,platform,ct,daily,slots=summarize(p)
    tabs=st.tabs(['Executive overview','Data assistant','Report center'])
    with tabs[0]:
        cols=st.columns(4)
        for col,label,value in zip(cols,['Posts','Interactions','Mean engagement','Linked comments'],[f"{k['total_posts']:,}",f"{k['total_interactions']:,.0f}",f"{k['avg_engagement_rate']:.2f}%",f'{len(cm):,}' if cm is not None else 'N/A']):
            with col: kpi_card(label,value)
        st.plotly_chart(style_fig(px.line(daily,x='date',y='interactions',color='platform',color_discrete_map=PLATFORM_COLORS,title='Recorded interactions by post date',markers=True)),use_container_width=True)
        left,right=st.columns(2)
        with left: st.plotly_chart(style_fig(px.bar(platform,x='platform',y='interactions',color='platform',color_discrete_map=PLATFORM_COLORS,title='Platform interactions')),use_container_width=True)
        with right: st.plotly_chart(style_fig(px.bar(ct,x='avg_engagement_pct',y='content_type',orientation='h',title='Mean engagement by content type (%)',hover_data=['posts'])),use_container_width=True)
        st.subheader('Automated insights')
        for item in insights(p): st.write('• '+item)
    with tabs[1]:
        st.caption('Local, read-only intent-based assistant. No external API or generative LLM. Answers are computed from the current filters.')
        question=st.text_input('Ask about your data',placeholder='Which platform performs best?',key='p4_question')
        st.caption('Try: summary, compare platforms, top posts, best posting time, content performance, daily trend, comment sentiment.')
        if st.button('Analyze question',key='p4_ask') and question.strip():
            text,table=answer(question,p,cm)
            st.write(text)
            if table is not None: st.dataframe(table,use_container_width=True,hide_index=True)
    with tabs[2]:
        st.write('Generate an aggregate report for the current filters. No raw comment text or credentials are exported.')
        st.json(scope,expanded=False)
        st.download_button('Download Excel report',excel_report(p,scope),'socialiq_analytics.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='p4_xlsx')
        try:
            report=pdf_report(p,scope)
            st.download_button('Download PDF brief',report,'socialiq_analytics.pdf','application/pdf',key='p4_pdf')
        except ImportError:
            st.info('PDF export requires reportlab. Install requirements-reports.txt.')
