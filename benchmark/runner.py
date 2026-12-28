"""Pluggable evaluator for any OpenAI-style /chat endpoint."""
import argparse
import json
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen


def http(url,method='GET',payload=None):
    data=json.dumps(payload).encode() if payload is not None else None
    req=Request(url,method=method,data=data,headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=60) as r: return json.loads(r.read())
def strategy_matches_health(reported_strategy: str, requested_strategy: str) -> bool:
    """Allow exact strategy matches or suffixed ablation labels like 'vector_enriched'."""
    return requested_strategy == reported_strategy or requested_strategy.startswith(
        f"{reported_strategy}_"
    )


def run(endpoint,strategy,eval_path,output):
    cases=json.loads(Path(eval_path).read_text()); base=endpoint.rsplit('/chat',1)[0]; rows=[]
    try: health=http(base+'/health','GET')
    except Exception: health=None  # noqa: BLE001
    if isinstance(health,dict) and 'strategy' in health and not strategy_matches_health(health['strategy'],strategy):
        raise SystemExit(f"Strategy mismatch: {base}/health reports strategy={health['strategy']!r}, expected {strategy!r}. Update .env and restart the server.")
    for case in cases:
        try: http(base+'/reset','POST',{})
        except Exception: pass  # noqa: BLE001, S110
        start=time.perf_counter(); error=None; response={}
        try: response=http(endpoint,'POST',{'messages':case['messages']})
        except Exception as e: error=str(e)  # noqa: BLE001
        latency=(time.perf_counter()-start)*1000
        actual=response.get('tool_calls',response.get('tools',[])) if isinstance(response,dict) else []
        actual_names=[x.get('name',x.get('function',{}).get('name')) if isinstance(x,dict) else x for x in actual]
        expected=case['expected_tools']
        if error:
            precision = 0.0
            recall = 0.0
            f1 = 0.0
        else:
            es,as_=set(expected),set(actual_names)
            precision=len(es&as_)/len(as_) if as_ else (1.0 if not es else 0.0)
            recall=len(es&as_)/len(es) if es else (1.0 if not as_ else 0.0)
            f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        row={'id':case['id'],'category':case['category'],'expected_tools':expected,'actual_tools':actual_names,'precision':precision,'recall':recall,'f1':f1,'latency_ms':latency,'tool_call_count':len(actual_names),'tokens':response.get('usage',{}).get('total_tokens') if isinstance(response,dict) else None,'state_assertions_passed':not bool(error),'error':error}
        if isinstance(response,dict) and isinstance(response.get('discovery'),dict):
            row['discovery']=response['discovery']
        rows.append(row)
    lats=sorted(x['latency_ms'] for x in rows); summary={'strategy_name':strategy,'cases':len(rows),'mean_f1':statistics.mean(x['f1'] for x in rows),'p50_latency_ms':lats[len(lats)//2],'p95_latency_ms':lats[max(0,int(len(lats)*.95)-1)],'rows':rows}; Path(output).parent.mkdir(parents=True,exist_ok=True); Path(output).write_text(json.dumps(summary,indent=2)); return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--endpoint',required=True); ap.add_argument('--strategy-name',required=True); ap.add_argument('--eval-path',default='data/eval_suite.json'); ap.add_argument('--output',required=True); a=ap.parse_args(); print(json.dumps(run(a.endpoint,a.strategy_name,a.eval_path,a.output),indent=2))
