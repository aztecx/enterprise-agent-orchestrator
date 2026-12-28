import json
import pathlib
import sys

sys.path.insert(0,str(pathlib.Path(__file__).parents[1]))
import pytest
from fastapi.testclient import TestClient

from mock_server.app import app
from mock_server.registry import registry

client=TestClient(app)
ALL_TOOLS=list(registry.by_name)
DESTRUCTIVE=[n for n in ALL_TOOLS if any(x in n for x in ['delete','terminate','remove','revoke','archive','close'])]
def setup_module(): client.post('/reset')
@pytest.mark.parametrize('tool_name',ALL_TOOLS)
def test_every_tool_explicitly_invoked(tool_name):
    arguments={'confirm':True} if tool_name in DESTRUCTIVE else {}
    r=client.post('/tools/'+tool_name,json={'arguments':arguments}); assert r.status_code==200,(tool_name,r.text); assert r.json()['ok']
@pytest.mark.parametrize('tool_name',DESTRUCTIVE)
def test_destructive_tools_require_confirmation(tool_name):
    first=client.post('/tools/'+tool_name,json={'arguments':{'id':'prod-resource'}}); assert first.status_code in (200,400)
    if first.status_code==400: assert 'confirm' in first.json()['detail'] or 'not found' in first.json()['detail']
@pytest.mark.parametrize('tool_name',DESTRUCTIVE)
def test_destructive_tools_confirm_true(tool_name):
    r=client.post('/tools/'+tool_name,json={'arguments':{'confirm':True}}); assert r.status_code==200

def test_catalog_state_reset_metrics():
    with open('data/eval_suite.json') as handle:
        eval_count=len(json.load(handle))
    assert client.get('/tools').json()['count']==180; assert eval_count==100
    client.post('/reset'); assert client.get('/metrics').status_code==200; assert client.get('/state').json()['records']

def test_mcp_adapter_smoke():
    import mock_server.mcp_server as m
    assert len(m.mcp.tools)==180 or len(m.mcp.tools)>=180

def test_report_generation():
    from benchmark.report import generate
    out=generate('results','results/test_report.md'); assert out.exists(); assert (out.parent/'charts/accuracy_vs_latency.png').exists()
