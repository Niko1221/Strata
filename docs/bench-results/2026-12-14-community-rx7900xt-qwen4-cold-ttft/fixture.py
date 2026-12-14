import argparse, hashlib, http.client, json, random, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--config',required=True);p.add_argument('--label',required=True);p.add_argument('--quick',action='store_true')
a=p.parse_args(); cf=json.load(open(a.config)); port=cf['port']; key=cf.get('api_key'); host='127.0.0.1'
headers={'Content-Type':'application/json'}
if key: headers['Authorization']='Bearer '+key
def get(path):
 c=http.client.HTTPConnection(host,port,timeout=8);c.request('GET',path,headers=headers);r=c.getresponse();b=r.read();c.close()
 if r.status!=200: raise RuntimeError(f'{path} returned {r.status}')
 return json.loads(b)
model=get('/v1/models')['data'][0]['id']
def make_doc(rows,seed):
 rng=random.Random(seed)
 return '\n'.join(f'Record {i:04d}: section {rng.randrange(100,980)}, value {rng.randrange(10000,98000)}, timestamp {rng.randrange(10000,98000)}, status OK.' for i in range(rows))
def run(tag,messages,reason,expected=None,cap=180,extra=None):
 d=dict(model=model,messages=messages,stream=True,max_tokens=cap,temperature=0,reasoning_effort=reason,stream_options={'include_usage':True})
 if extra:d.update(extra)
 c=http.client.HTTPConnection(host,port,timeout=175)
 t0=time.monotonic();c.request('POST','/v1/chat/completions',json.dumps(d),headers)
 r=c.getresponse()
 if r.status!=200:raise RuntimeError((tag,r.status,r.read(400).decode(errors='replace')))
 first=fr=fv=None;usage={};timings={};output='';thought=''
 try:
  for line in r:
   if not line.startswith(b'data:'):continue
   raw=line.split(b':',1)[1].strip()
   if raw==b'[DONE]':break
   obj=json.loads(raw); dt=time.monotonic()-t0
   if obj.get('usage'): usage=obj['usage']
   if obj.get('timings'): timings=obj['timings']
   for z in obj.get('choices',[]):
    dd=z.get('delta',{})
    if dd.get('reasoning_content') or dd.get('reasoning'):
     fr=fr or dt;first=first or dt
     thought+=dd.get('reasoning_content') or dd.get('reasoning') or ''
    if dd.get('content'):
     fv=fv or dt;first=first or dt;output+=dd['content']
 finally:c.close()
 rec=dict(profile=a.label,case=tag,prompt_tokens=usage.get('prompt_tokens'),first=first,reason=fr,visible=fv,elapsed=time.monotonic()-t0,answer=output.strip()[:56] if expected else None,correct=None if expected is None else output.strip().casefold().strip('` .')==expected.casefold(),usage=usage,timings=timings,chars=len(output),content_sha=hashlib.sha256(output.encode()).hexdigest(),reason_sha=hashlib.sha256(thought.encode()).hexdigest())
 print(json.dumps(rec),flush=True);return output,thought
def prompts(rows,seed,code):
 return [{'role':'system','content':'This is a synthetic records test. Follow the user output format exactly.'},{'role':'user','content':f'These are distractor records. You will be asked to repeat a specified word.\n{make_doc(rows,seed)}\nNow output exactly this word: {code}'}]



def cold_separate():
    run('separate',[{'role':'user','content':'Independent fixture: name the capital of Tasmania.'}],'none',cap=5)
def needle(seed, secret, rows=1090):
    body=make_doc(rows,seed).splitlines()
    body.insert(min(rows//3,143),f'Important earlier record: HARBOUR access word is {secret}.')
    return [{'role':'system','content':'Read the fixture, then give only the requested word.'},{'role':'user','content':'\n'.join(body)+'\nWhat was the HARBOUR access word? Output only the word.'}]

for i in range(3):
    cold_separate()
    run(f"cold-5k-{i+1}",needle(94004+i*39,"LAVENDER",150),"high","LAVENDER",220)
for i in range(1):
    cold_separate()
    run(f"decode-repeat-{i+1}",[{'role':'user','content':'Write the natural numbers 1 to 120 in order, separated by commas, without commentary.'}],'none',cap=170)
cold_separate()
run("cold-36k-retrieval-1",needle(363678,"MARIGOLD"),"high","MARIGOLD",220)

for tag,body,answer in [('arithmetic','Compute the sum of the integers from 37 through 89 inclusive. Reply with the integer only.','3339'),('format','In exactly five comma-separated words, name five common vegetables.','')]:
 cold_separate()
 run(tag,[{'role':'user','content':body}],'high',answer or None,220)
