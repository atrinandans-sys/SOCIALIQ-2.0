from io import BytesIO
from datetime import date
import pandas as pd
import pytest
from backend.portfolio import scope_data, summarize, answer, insights
from backend.reporting import excel_report, pdf_report

@pytest.fixture
def sample():
    p=pd.DataFrame({'platform':['Instagram']*4+['Facebook'],'post_id':['a','b','c','d','a'],'post_date':pd.to_datetime(['2026-01-01']*5),'content_type':['Reel']*4+['=1+1'],'likes':[10]*5,'comments':[2]*5,'shares':[1]*5,'followers':[100]*5,'total_interactions':[13]*5,'engagement_rate':[13.]*5,'day_of_week':['Thursday']*5,'post_hour':[10]*5})
    c=pd.DataFrame({'platform':['Instagram','Facebook','Instagram'],'post_id':['a','a','x'],'comment_text':['great','bad','unlinked']})
    return p,c

def test_scope(sample):
    p,c=sample
    selected, linked=scope_data(p,c,['Instagram'],date(2026,1,1),date(2026,1,1),['Reel'])
    assert len(selected)==4 and len(linked)==1 and linked.iloc[0].comment_text=='great'
    assert summarize(selected)[0]['total_interactions']==52
    assert len(insights(selected))==3

def test_assistant(sample):
    p,c=sample
    assert '5 posts' in answer('summary',p,c)[0]
    assert len(answer('compare platforms',p,c)[1])==2
    assert len(answer('best posting time',p,c)[1])==1
    assert 'Unsupported' in answer('write a poem',p,c)[0]
    assert 'No linked' in answer('sentiment',p,None)[0]
    assert '4 posts' in answer('Instagram summary',p,c)[0]

def test_empty_scope(sample):
    p,c=sample
    selected,linked=scope_data(p,c,[],date(2026,1,1),date(2026,1,1),['Reel'])
    assert selected.empty and linked.empty
    assert 'No posts' in answer('summary',selected,linked)[0]

def test_excel(sample):
    from openpyxl import load_workbook
    b=load_workbook(BytesIO(excel_report(sample[0],{'Scope':'test'})))
    assert b.sheetnames==['Overview','Platforms','Content','Daily trend','Posting slots','Insights']
    assert any(cell.value=='=1+1' and cell.data_type=='s' for cell in b['Content']['A'])
    assert b['Overview']['B2'].value==5

def test_pdf(sample):
    pytest.importorskip('reportlab')
    assert pdf_report(sample[0],{'Scope':'test'}).startswith(b'%PDF-')
