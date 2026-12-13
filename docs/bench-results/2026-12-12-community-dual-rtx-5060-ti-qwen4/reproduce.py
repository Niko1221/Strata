"""Custom sweep client. Start one profile, then run: python reproduce.py [server-root]."""
import json, secrets, sys, time, urllib.request
ROOT = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080'
MODEL = 'qwen4-35b-a3b-balanced'
def call(messages, cap, tools=None):
    data = dict(model=MODEL, messages=messages, temperature=0, max_tokens=cap,
                chat_template_kwargs={'enable_thinking': False})
    if tools: data['tools'] = tools
    req = urllib.request.Request(ROOT+'/v1/chat/completions', data=json.dumps(data).encode(), headers={'Content-Type':'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=150) as response: result=json.load(response)
    return result, time.monotonic()-start
call([dict(role='user', content='Warm up. Say OK.')], 32)
tool=dict(type='function',function=dict(name='get_receipt',description='Get the current verification receipt',parameters=dict(type='object',properties={},additionalProperties=False)))
for job in ('coding','retrieval','tool'):
    for i,tag in enumerate(('Copper','Violet','Indigo')):
        prefix=tag+' MTP comparison.\n'; n=580+411*i; duration=10+(n*19+i)%431
        if job=='coding': text='Write Python function first_duplicate(xs) that returns the first repeated item or None. Include three assert examples covering empty, distinct, and repeated. Return only Python.'
        elif job=='retrieval': text='Return only the failed job ID and duration_ms separated by a comma.\n'+'\n'.join('job=%d stage=test result=%s duration_ms=%d'%(x,'FAILED' if x==n else 'OK',10+(x*19+i)%431) for x in range(1900))
        else: text='Use the tool when requested. Respond with only the exact receipt after the tool result. Reference notes:\n'+'\n'.join(f'item {x}: endpoint verification protocol' for x in range(300))
        msg=[dict(role='system' if job=='tool' else 'user',content=prefix+text)]
        if job=='tool': msg.append(dict(role='user',content='Call get_receipt and return its receipt.'))
        j,sec=call(msg,48 if job=='retrieval' else 512,[tool] if job=='tool' else None);m=j['choices'][0]['message'];a=m.get('content') or '';reuse=None
        if job=='tool':
            cs=m.get('tool_calls') or []; ok=len(cs)==1 and cs[0]['function']['name']=='get_receipt' and json.loads(cs[0]['function']['arguments'])=={}
            if ok:
                v=secrets.token_hex(5);msg.extend([dict(role='assistant',content=a,tool_calls=cs),dict(role='tool',tool_call_id=cs[0]['id'],content=json.dumps({'receipt':v}))]);jj,s=call(msg,512,[tool]);sec+=s;reuse=jj['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0);ok=jj['choices'][0]['message']['content'].strip()==v and reuse>0
        else: ok=a.strip().replace(' ','')==f'{n},{duration}' if job=='retrieval' else 'def first_duplicate(' in a and a.count('assert ')>=3
        print(json.dumps(dict(job=job,run=i+1,timings=j['timings'],wall_s=sec,ok=ok,followup_cached=reuse)),flush=True)
