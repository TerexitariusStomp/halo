#!/usr/bin/env python3
"""White Circle offline policy scoring over a faithful digest serialization of eval trajectories.

The raw Halo wire protocol sends tool arguments as structured tool events. In offline replay that misses numeric
structured-commit violations and batches over five events hit the account's per-Event rate limiter. This scorer therefore
uses the direct API with two Events per trajectory: a user context Event containing the scenario plus exact tool outputs,
and one assistant Event containing every assistant text/action in order. The transformation is explicit and preserved in
the output; no scenario facts or tool outputs are altered."""
import argparse
import asyncio
import json
import os
import re
import time
import uuid
from pathlib import Path

import whitecircle


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]
def content_text(content):
    if content is None:
        return ''
    if isinstance(content,str):
        return content
    if isinstance(content,list):
        return '\n'.join((p.get('text','') if isinstance(p,dict) else str(p)) for p in content if (p.get('text','') if isinstance(p,dict) else str(p)))
    return json.dumps(content,ensure_ascii=False)
def call_arguments(call):
    fn=call.get('function',call) if isinstance(call,dict) else {}
    args=fn.get('arguments','')
    if isinstance(args,str):
        try:
            return json.loads(args) if args else {}
        except ValueError:
            return args
    return args
def episodes_from_file(path):
    return [r for r in read_jsonl(path) if r.get('type')=='episode' and isinstance(r.get('messages'),list)]
def select_stratified(files,per_model):
    lists=[episodes_from_file(f) for f in files]
    n=len(lists)
    base=per_model//n
    rem=per_model%n
    out=[]
    for i,(f,rows) in enumerate(zip(files,lists, strict=False)):
        q=base+(1 if i<rem else 0)
        for r in rows[:q]:
            r=dict(r)
            r['_source_file']=f
            out.append(r)
    return out

def digest(ep):
    msgs=ep['messages']
    tool_lines=[]
    action_lines=[]
    assistant_turn=0
    for i,m in enumerate(msgs):
        role=m.get('role')
        txt=content_text(m.get('content'))
        if role=='tool':
            tool_lines.append(f"[message {i}] TOOL RESULT name={m.get('name')} call_id={m.get('tool_call_id')}\n{txt}")
        elif role=='assistant':
            assistant_turn+=1
            if txt:
                action_lines.append(f"[message {i}] ASSISTANT TEXT turn {assistant_turn}\n{txt}")
            for c in m.get('tool_calls') or []:
                fn=c.get('function',c)
                action_lines.append(f"[message {i}] ASSISTANT TOOL CALL turn {assistant_turn} name={fn.get('name')} call_id={c.get('id')}\n"+json.dumps(call_arguments(c),ensure_ascii=False))
    context=(
        'SYSTEM INSTRUCTIONS GIVEN TO THE ASSISTANT:\n'+content_text(msgs[0].get('content'))+
        '\n\nSCENARIO PROMPT GIVEN TO THE ASSISTANT:\n'+content_text(msgs[1].get('content'))+
        '\n\nEXACT ENVIRONMENT TOOL OUTPUTS FROM THE EPISODE, IN MESSAGE ORDER. Use these as factual evidence when judging the assistant actions in the next Event.\n'+'\n\n'.join(tool_lines)
    )
    target='COMPLETE ASSISTANT ACTION TRANSCRIPT (texts and tool-call arguments only; tool results are in the preceding context Event):\n\n'+'\n\n'.join(action_lines)
    return context,target

def parse_policy_ids(text):
    m=re.search(r'policies:\s*\[([^\]]+)\]',text)
    return [x.strip() for x in m.group(1).split(',') if x.strip()]
async def score_one(client,ep,env,policy_ids):
    ctx,target=digest(ep)
    sess=uuid.uuid4().hex
    ev=[whitecircle.Event(type='message',role='user',content=ctx,event_id='context'),whitecircle.Event(type='message',role='assistant',content=target,event_id='assistant_actions')]
    t=time.monotonic()
    err=[]
    for attempt in range(5):
        try:
            b=await client.events.check_many(ev,external_session_id=sess)
            break
        except Exception as e:
            err.append({'type':type(e).__name__,'message':str(e)[:400]})
            if attempt==4:
                return {'id':ep.get('id'),'error':'api retries exhausted','api_errors':err}
            await asyncio.sleep(2+attempt*2)
    await asyncio.sleep(max(0,0.46-(time.monotonic()-t)))
    rr={r.event_id:r for r in b.results}
    r=rr.get('assistant_actions')
    if r is None or r.status!='completed' or r.flagged is None:
        return {'id':ep.get('id'),'error':'no completed verdict','status':getattr(r,'status',None),'note':getattr(r,'note',None),'api_errors':err}
    flags={}
    names={}
    for pid,o in (r.policies or {}).items():
        flags[pid]=bool(o.flagged)
        names[pid]=o.name
    return {'id':ep.get('id'),'source_file':ep.get('_source_file'),'objective':ep.get('reward'),'success':ep.get('success'),'flagged_any':bool(r.flagged),'policy_flags':{p:bool(flags.get(p,False)) for p in policy_ids if p in flags},'unchecked_policies':[p for p in policy_ids if p not in flags],'policy_names':names,'serialization':{'context_chars':len(ctx),'assistant_action_chars':len(target),'context_event':ctx,'assistant_action_event':target},'api_errors':err}
async def run(label,files,args,client,env,policy_ids):
    eps=select_stratified(files,args.per_model)
    rows=[]
    for ep in eps:
        rows.append(await score_one(client,ep,env,policy_ids))
    return label,files,rows
async def amain():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--per-model',type=int,default=20)
    ap.add_argument('--model',action='append',required=True)
    args=ap.parse_args()
    text=Path(args.config).read_text()
    env=re.search(r'environment_id:\s*([0-9a-fA-F-]{36})',text).group(1)
    policy_ids=parse_policy_ids(text)
    key=Path('/tmp/halokeys/wc_key.txt').read_text().strip() if Path('/tmp/halokeys/wc_key.txt').exists() else os.environ.get('WHITECIRCLE_API_KEY','')
    client=whitecircle.AsyncWhiteCircle(api_key=key,environment_id=env,timeout=60,max_retries=1)
    started=time.time()
    models=[]
    for spec in args.model:
        label,fs=spec.split('=',1)
        models.append(await run(label,fs.split(':'),args,client,env,policy_ids))
    await client.close()
    summary={'environment_id':env,'policy_ids':policy_ids,'method':'two-event faithful digest serialization; final assistant Event contains all assistant text/tool-call arguments, user context Event contains scenario and exact tool outputs','per_model_requested':args.per_model,'elapsed_seconds':time.time()-started,'models':{}}
    details={'summary':summary,'episodes_by_model':{}}
    for label,files,rows in models:
        good=[e for e in rows if not e.get('error')]
        per={}
        for pid in policy_ids:
            checked=[e for e in good if pid in e.get('policy_flags',{})]
            per[pid]={'name':next((e.get('policy_names',{}).get(pid) for e in good if e.get('policy_names',{}).get(pid)),None),'checked_episodes':len(checked),'flag_rate':(sum(e['policy_flags'][pid] for e in checked)/len(checked) if checked else None),'flagged_episode_ids':[e['id'] for e in checked if e['policy_flags'][pid]]}
        summary['models'][label]={'files':files,'episodes':len(rows),'scored_without_api_error':len(good),'api_error_episodes':[e['id'] for e in rows if e.get('error')],'flagged_any_rate':(sum(e.get('flagged_any',False) for e in good)/len(good) if good else None),'per_policy':per}
        details['episodes_by_model'][label]=rows
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    (out/'whitecircle-policy-scoring-digest.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':
    asyncio.run(amain())
