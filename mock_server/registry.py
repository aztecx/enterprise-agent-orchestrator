"""OpenAI-compatible catalog and generic, database-backed execution layer."""
import uuid
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from mock_server import db


class ToolArgs(BaseModel):
    id: str|None = Field(default=None, description='Record identifier when operating on an existing record')
    query: str|None = Field(default=None, description='Search or filter text')
    name: str|None = Field(default=None, description='Name for a new or updated record')
    text: str|None = Field(default=None, description='Message, comment, or document text')
    status: str|None = Field(default=None, description='New lifecycle status')
    owner: str|None = Field(default=None, description='User or team owner')
    environment: str|None = Field(default=None, description='Environment such as staging or production')
    value: Any|None = Field(default=None, description='Additional structured value')
    confirm: bool=False


def make_domain_specs(domain,names):
    return [(f'{domain}_{name}', desc, ToolArgs) for name,desc in [(n,n.replace('_',' ')) for n in names]]

class Registry:
    def __init__(self):
        self.specs=[]
        from mock_server.tools import (
            cloud_tools,
            docs_tools,
            github_tools,
            incidents_tools,
            slack_tools,
            tickets_tools,
        )
        for mod in [github_tools,tickets_tools,slack_tools,cloud_tools,incidents_tools,docs_tools]: self.specs.extend(mod.TOOLS)
        self.by_name={x[0]:x for x in self.specs}
    def schemas(self):
        out=[]
        for name,desc,model in self.specs:
            props={k:v for k,v in model.model_json_schema().get('properties',{}).items()}
            out.append({'type':'function','function':{'name':name,'description':desc[:120],'parameters':{'type':'object','properties':props,'required':[],'additionalProperties':False}}})
        return out
    def execute(self,tool,args):
        if tool not in self.by_name: raise ValueError(f'Unknown tool: {tool}')
        try: parsed=ToolArgs.model_validate(args or {})
        except ValidationError as e: raise ValueError(f'Invalid arguments: {e}')
        if parsed.id and parsed.id.startswith('missing'): raise ValueError(f'Record not found: {parsed.id}')
        domain=tool.split('_',1)[0]; operation=tool[len(domain)+1:]
        resource=self._resource(operation)
        existing=db.get_record(parsed.id) if parsed.id else None
        destructive=any(x in operation for x in ['delete','terminate','remove','revoke','archive','close'])
        if existing is None and parsed.id: raise ValueError(f'Record not found: {parsed.id}')
        if operation.startswith(('list','search','get_','list_')) or operation in ('get_current_oncall','get_cost_summary','get_presence'):
            rows=db.all_records(domain,resource)
            if parsed.id: rows=[r for r in rows if r['id']==parsed.id]
            if parsed.query: rows=[r for r in rows if parsed.query.lower() in str(r).lower()]
            return {'ok':True,'tool':tool,'count':len(rows),'records':rows}
        if destructive and not parsed.confirm: raise ValueError('Destructive action requires confirm=true')
        if existing:
            rec=existing.copy(); rec.update({k:v for k,v in {'name':parsed.name,'text':parsed.text,'status':parsed.status,'owner':parsed.owner,'environment':parsed.environment}.items() if v is not None}); rec.setdefault('domain',domain); rec.setdefault('resource',resource)
        else:
            rid=parsed.id or f'{domain[:3]}-{uuid.uuid4().hex[:8]}'; rec={'id':rid,'domain':domain,'resource':resource,'name':parsed.name or rid,'text':parsed.text,'status':parsed.status or ('resolved' if operation.startswith('resolve') else 'open'),'owner':parsed.owner,'environment':parsed.environment or 'staging'}
        if 'comment' in operation or 'message' in operation or operation in ('reply_to_thread','send_dm','add_timeline_event','add_page_comment'): rec['text']=parsed.text or ''
        if operation.startswith(('delete', 'terminate', 'remove', 'revoke', 'archive')):
            db.delete_record(rec['id'],tool); return {'ok':True,'tool':tool,'deleted_id':rec['id']}
        return {'ok':True,'tool':tool,'record':db.write_record(rec,'upsert',tool)}
    @staticmethod
    def _resource(op):
        for key in ['repository','pull_request','commit','issue','branch','workflow','review','channel','message','reminder','user','service','deployment','instance','bucket','function','environment','alert','schedule','incident','runbook','status_page','page','architecture_doc','postmortem','permission','version','tag','sprint','comment','label','cycle']:
            if key in op: return key
        return op.split('_')[-1]
registry=Registry()
