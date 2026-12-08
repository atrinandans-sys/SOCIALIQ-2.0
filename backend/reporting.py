"""In-memory exports of the current dashboard scope. No secrets or raw comment text."""
from io import BytesIO
from backend.portfolio import summarize, insights


def excel_report(posts, scope):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    import pandas as pd
    k,p,c,d,s = summarize(posts)
    wb = Workbook(); wb.remove(wb.active)
    def sheet(name, headers, rows):
        ws = wb.create_sheet(name); ws.append(headers)
        for row in rows:
            ws.append([None if pd.isna(v) else v for v in row])
            # Force all string data to literal text, including user-provided values.
            for cell in ws[ws.max_row]:
                if isinstance(cell.value,str): cell.data_type = 's'
        for cell in ws[1]:
            cell.font = Font(bold=True,color='FFFFFF'); cell.fill = PatternFill('solid',fgColor='253659')
        ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(55,max(14,max(len(str(x.value or '')) for x in col)+2))
        return ws
    sheet('Overview',['Metric','Value'],list(k.items())+list(scope.items())+[('Data caveat','Dataset provenance must be verified; not live metrics.')])
    for name,frame in [('Platforms',p),('Content',c),('Daily trend',d),('Posting slots',s)]:
        sheet(name,list(frame.columns),frame.round(3).itertuples(index=False,name=None))
    sheet('Insights',['Observation'],[(i,) for i in insights(posts)])
    out=BytesIO(); wb.save(out); return out.getvalue()


def pdf_report(posts, scope):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from xml.sax.saxutils import escape
    k,p,_,_,_ = summarize(posts)
    buf=BytesIO(); styles=getSampleStyleSheet()
    def para(text,style='BodyText'): return Paragraph(escape(str(text)),styles[style])
    story=[para('SOCIALIQ 2.0 | Analytics brief','Title'), para('Filtered dataset snapshot. Not live metrics; verify data provenance.'),Spacer(1,12)]
    for key,value in scope.items(): story.append(para(f'{key}: {value}'))
    story += [Spacer(1,12),para('Key performance indicators','Heading2'),para(f"Posts: {k['total_posts']:,} | Interactions: {k['total_interactions']:,.0f} | Mean engagement: {k['avg_engagement_rate']:.2f}%"),para('Platform comparison','Heading2')]
    rows=[['Platform','Posts','Interactions','Mean ER (%)']]+[[para(r.platform),str(r.posts),f'{r.interactions:,.0f}',f'{r.avg_engagement_pct:.2f}'] for r in p.itertuples()]
    table=Table(rows,colWidths=[120,75,110,100],repeatRows=1,hAlign='LEFT'); table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#253659')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('BOTTOMPADDING',(0,0),(-1,0),8),('TOPPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#eef2f8')])]))
    story += [table, Spacer(1,12),para('Automated observations','Heading2')]+[para(i) for i in insights(posts)]
    story += [Spacer(1,12),para('Engagement is averaged across posts. Observations are descriptive, not causal predictions. Report excludes raw comment text.')]
    def footer(canvas,doc):
        canvas.setFont('Helvetica',9); canvas.drawString(42,24,'SOCIALIQ | Local analytics'); canvas.drawRightString(A4[0]-42,24,str(doc.page))
    SimpleDocTemplate(buf,pagesize=A4,rightMargin=42,leftMargin=42,topMargin=42,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
    return buf.getvalue()
