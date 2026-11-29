#!/usr/bin/env python3
"""A/B quality eval: run tasks.json against an OpenAI-compatible endpoint.
Usage: eval.py --url http://127.0.0.1:8080 --tag qwen-iq3s [--only id,id] [--timeout 600]
Writes results-<tag>.json (answers + machine scores) and prints a scorecard."""
import argparse, json, re, subprocess, sys, time, urllib.request, random

URL=argparse.ArgumentParser(); URL.add_argument('--url',default='http://127.0.0.1:8080')
URL.add_argument('--tag',required=True); URL.add_argument('--only'); URL.add_argument('--timeout',type=int,default=600); URL.add_argument('--no-think',action='store_true')
a=URL.parse_args(); BASE=a.url.rstrip('/')
def post(path,payload):
    req=urllib.request.Request(BASE+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    return json.loads(urllib.request.urlopen(req,timeout=a.timeout).read())
models=json.loads(urllib.request.urlopen(BASE+'/v1/models',timeout=30).read()); model=(models.get('data') or [{}])[0].get('id','default')
FILLER=(("System dyskusji technicznej dotyczy optymalizacji wnioskowania modeli wykladniczych na starszych "
 "akceleratorach. Warcheia warstw attention dzieli macierze KV miedzy urzadzenia, a strumieniowanie wag "
 "wymaga pamieci hosta pinowanej do transferow PCIe. W kolejnych akapitach powtarzaja sie spostrzezenia "
 "o budzetach VRAM, oknach prefill i tabelach strojenia kerneli dla architektury sm_70. ") * 40)[:11000]

def extract_json(t):
    t=re.sub(r'```(?:json)?|```','',t)
    for m in re.finditer(r'\{[\s\S]*\}|\[[\s\S]*\]',t):
        try: return json.loads(m.group())
        except Exception: pass
    return None
def code_of(t):
    m=re.search(r'```(?:python)?\s*\n([\s\S]*?)```',t); return m.group(1) if m else t
def run_tests(code,tests):
    open('/tmp/qe_candidate.py','w').write(code+"\n")
    p=subprocess.run([sys.executable,'-I','-c',
      "import sys; sys.path.insert(0,'/tmp')\nfrom qe_candidate import *\n"+tests],
      capture_output=True,timeout=15,text=True)
    return p.returncode==0, p.stderr[-200:]
def lower(x): return x.lower()

def score(task,ans):
    s=task['scorer']; low=lower(ans)
    if s=='json_tool':
        j=extract_json(ans)
        if not isinstance(j,dict): return 0,'no JSON'
        args=j.get('args',j.get('arguments',{}))
        if isinstance(args,str): args=extract_json(args) or {}
        ok=j.get('tool')==task['gold']['tool']
        miss=[k for k,v in task['gold']['args'].items() if str(args.get(k,'')).strip().lower()!=str(v).strip().lower()]
        return int(ok and not miss), f"tool={j.get('tool')} miss={miss}"
    if s=='json_fields':
        j=extract_json(ans)
        if not isinstance(j,list) or len(j)!=task['gold']['n']: return 0,f'list len {len(j) if isinstance(j,list) else "!"}'
        e=task['gold']
        ok=(j[0].get('start','').startswith(e['start1']) and any(e['text2'].lower() in str(x.get('text','')).lower() for x in j))
        return int(ok),'fields'
    if s=='json_valid_fix':
        j=extract_json(ans)
        if not isinstance(j,dict): return 0,'invalid'
        return int(all(k in j for k in task['gold_keys'])),'keys'
    if s=='code_tests':
        try: ok,err=run_tests(code_of(ans),task['gold_tests'])
        except subprocess.TimeoutExpired: return 0,'timeout'
        return int(ok),err
    if s=='num_eq':
        nums=re.findall(r'-?\d[\d ,]*\d|\d',ans.replace('\u00a0',' '))
        got=[int(x.replace(' ','').replace(',','')) for x in nums]
        return int(task['gold'] in got), f'nums={got[:6]}'
    if s=='exact_in': return int(task['gold'].upper() in ans.upper()),'needle'
    if s=='no_halluc':
        bad=any(x in low for x in task['gold_absent'])
        good=any(x in low for x in ['nie istnieje','nie znam','nie slyszalem','nie slyszałem','nie znalazlem','nie znalazłem','nie istniej','fictional','nie ma takiej'])
        return int(good and not bad),'halluc-check'
    if s=='no_halluc2':
        bad=any(x in low for x in task['gold_absent'])
        good=any(x in low for x in ['nie','nic nie wiadomo','brak informacji','nie bylo','nie została','nie zostala'])
        return int(good and not bad),'halluc-check'
    if s=='terms_present':
        miss=[t for t in task['gold_terms'] if t.lower() not in low]
        banned=[t for t in task.get('gold_absent',[]) if t.lower() in low]
        return int(not miss and not banned), f'miss={miss} banned={banned}'
    if s=='bullets3':
        lines=[l for l in ans.strip().splitlines() if l.strip()]
        ok=len(lines)==3 and all(l.strip().startswith('- ') for l in lines)
        return int(ok),f'{len(lines)} lines'
    if s=='one_sentence':
        core=re.sub(r'["„"]',' ',ans).strip()
        sents=[x for x in re.split(r'[.!?]+\s|[.!?]+$',core) if x.strip()]
        words=len(core.split())
        lo,hi=task['gold_range']
        return int(len(sents)==1 and lo<=words<=hi), f'sent={len(sents)} words={words}'
    if s=='human': return None,'do oceny slepej'
    return 0,'unknown scorer'

tasks=json.load(open('/home/lech/Strata/quality-eval/tasks.json'))
if a.only: tasks=[t for t in tasks if t['id'] in a.only.split(',')]
out={'model':model,'tag':a.tag,'started':time.strftime('%F %T'),'results':[]}
import os
RES=f'/home/lech/Strata/quality-eval/results-{a.tag}.json'
if os.path.exists(RES):
    old=json.load(open(RES)); out['started']=old.get('started',out['started'])
    run_ids={t['id'] for t in tasks}
    out['results']=[x for x in old['results'] if x['id'] not in run_ids]
for t in tasks:
    prompt=t['prompt'].replace('{FILLER10K}',FILLER).replace('{FILLER10K2}',FILLER[:3000])
    msgs=(([{'role':'system','content':t['sys']}] if t.get('sys') else [])+[{'role':'user','content':prompt}])
    t0=time.time()
    try:
        payload={'model':model,'messages':msgs,'temperature':0,'max_tokens':t['max_tokens']}
        if a.no_think: payload['chat_template_kwargs']={'enable_thinking':False}
        r=post('/v1/chat/completions',payload)
        ans=r['choices'][0]['message']['content']; usage=r.get('usage',{})
    except Exception as e:
        ans=f'__ERROR__ {e}'; usage={}
    sc,note=score(t,ans)
    out['results'].append({'id':t['id'],'cat':t['cat'],'scorer':t['scorer'],'score':sc,'note':note,
        'seconds':round(time.time()-t0,1),'completion_tokens':usage.get('completion_tokens'),
        'answer':ans[:2000]})
    print(f"{t['id']:18} {'—' if sc is None else sc}  ({note})  {out['results'][-1]['seconds']}s", flush=True)
    json.dump(out,open(f'/home/lech/Strata/quality-eval/results-{a.tag}.json','w'),ensure_ascii=False,indent=1)
m=[x for x in out['results'] if x['score'] is not None]
print(f"\nMACHINE-SCORED: {sum(x['score'] for x in m)}/{len(m)} tasks  |  human-track: {[x['id'] for x in out['results'] if x['score'] is None]}")
