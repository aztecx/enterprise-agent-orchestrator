import json
import logging
import time

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from mock_server import db
from mock_server.registry import registry

app=FastAPI(title='ApexCloud Engineering Mock Tool Server',version='2.0.0')
metrics={}
logger=logging.getLogger('apexcloud.requests')
class ToolRequest(BaseModel):
    arguments: dict=Field(default_factory=dict)
@app.middleware('http')
async def request_logging(request:Request, call_next):
    started=time.perf_counter(); response=await call_next(request); elapsed=(time.perf_counter()-started)*1000
    logger.info(json.dumps({'method':request.method,'path':request.url.path,'status':response.status_code,'latency_ms':round(elapsed,3)}))
    return response
@app.on_event('startup')
def startup():
    db.init_db()
    if not db.all_records(): db.reset()
@app.get('/tools')
def tools(): return {'tools':registry.schemas(),'count':len(registry.specs)}
@app.post('/tools/{tool_name}')
def call_tool(tool_name:str, request:ToolRequest):
    started=time.perf_counter(); entry=metrics.setdefault(tool_name,{'calls':0,'errors':0,'total_latency_ms':0.0})
    entry['calls']+=1
    try: return registry.execute(tool_name,request.arguments)
    except ValueError as e:
        entry['errors']+=1; raise HTTPException(400,detail=str(e))
    finally: entry['total_latency_ms']+=((time.perf_counter()-started)*1000)
@app.post('/reset')
def reset():
    db.reset(); return {'ok':True,'records':len(db.all_records()),'tools':len(registry.specs)}
@app.get('/state')
def state():
    c=db.connect(); count=c.execute('SELECT COUNT(*) FROM audit').fetchone()[0]; c.close(); return {'records':db.all_records(),'audit_count':count}
@app.get('/metrics')
def get_metrics():
    return {'tools':{k:{**v,'avg_latency_ms':round(v['total_latency_ms']/v['calls'],3) if v['calls'] else 0} for k,v in metrics.items()}}
