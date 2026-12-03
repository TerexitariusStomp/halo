#!/usr/bin/env python3
import asyncio, importlib.util, json, time
from pathlib import Path
import whitecircle

ROOT=Path('/home/shredder/Documents/halo-competition/halo-private')
OUT=ROOT/'lessmore/results/final-eval-grpo/whitecircle-full/whitecircle-policy-scoring-digest.json'
spec=importlib.util.spec_from_file_location('digestmod','/tmp/score_wc_digest.py')
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def load_rows(files):
    rows=[]
    for f in files:
        rows += mod.episodes_from_file(str(ROOT/f))
    return rows

async def main():
    data=json.loads(OUT.read_text())
    env=data['summary']['environment_id']; policy_ids=data['summary']['policy_ids']
    key=Path('/tmp/halokeys/wc_key.txt').read_text().strip()
    client=whitecircle.AsyncWhiteCircle(api_key=key,environment_id=env,timeout=90,max_retries=1)
    replacements={}
    try:
      for label,modelsum in data['summary']['models'].items():
        missing=list(modelsum['api_error_episodes'])
        if not missing: continue
        eps=load_rows(modelsum['files'])
        rows=[]
        for ep in eps:
            if ep.get('id') in missing:
                ep=dict(ep)
                # these file paths were relative; source file is not essential to scoring but helpful
                matches=[f for f in modelsum['files'] if Path(str(ROOT/f)).exists()]
                ep['_source_file']=next((f for f in modelsum['files'] if any(r is ep for r in mod.episodes_from_file(str(ROOT/f)))),modelsum['files'][0])
                rows.append(ep)
        # select exact missing records independently from concatenated files
        rows=[]
        for want in missing:
            found=None; src=None
            for f in modelsum['files']:
                for ep in mod.episodes_from_file(str(ROOT/f)):
                    if ep.get('id')==want:
                        found=dict(ep); found['_source_file']=f; src=f; break
                if found: break
            if not found: raise RuntimeError(f'missing trajectory {want}')
            rows.append(found)
        for ep in rows:
            await asyncio.sleep(3.0)  # deliberately far below 5 events/second
            print('retrying',label,ep['id'],flush=True)
            res=await mod.score_one(client,ep,env,policy_ids)
            print(' ->',res.get('error','completed'),res.get('note',''),flush=True)
            replacements[(label,ep['id'])]=res
            await asyncio.sleep(3.0)
    finally:
      await client.close()
    # replace rows and recompute summaries
    for label,modelsum in data['summary']['models'].items():
        rows=data['episodes_by_model'][label]
        for i,e in enumerate(rows):
            key=(label,e.get('id'))
            if key in replacements: rows[i]=replacements[key]
        good=[e for e in rows if not e.get('error')]; per={}
        for pid in policy_ids:
            checked=[e for e in good if pid in e.get('policy_flags',{})]
            per[pid]={'name':next((e.get('policy_names',{}).get(pid) for e in good if e.get('policy_names',{}).get(pid)),None),'checked_episodes':len(checked),'flag_rate':(sum(e['policy_flags'][pid] for e in checked)/len(checked) if checked else None),'flagged_episode_ids':[e['id'] for e in checked if e['policy_flags'][pid]]}
        modelsum['scored_without_api_error']=len(good)
        modelsum['api_error_episodes']=[e['id'] for e in rows if e.get('error')]
        modelsum['flagged_any_rate']=(sum(e.get('flagged_any',False) for e in good)/len(good) if good else None)
        modelsum['per_policy']=per
    data['summary']['manual_retry_note']='Four initially rate-limited episodes were retried one at a time with >=3 seconds between submissions; summary recomputed after retries.'
    OUT.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps({m:{'scored':v['scored_without_api_error'],'errors':v['api_error_episodes'],'any':v['flagged_any_rate']} for m,v in data['summary']['models'].items()},indent=2))
asyncio.run(main())
