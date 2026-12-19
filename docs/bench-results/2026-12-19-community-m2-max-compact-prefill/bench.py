import json,urllib.request,time,sys,subprocess
for length in (50, 2050):
    message=f"{length}-9 "+ " test"*length + " 日本語で日本の四季について詳しく説明してください。"
    warm = dict(model="qwen4-35b-a3b-compact",messages=[dict(role="user",content=message)],temperature=0,max_tokens=3,reasoning_effort="off")
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",data=json.dumps(warm).encode(),headers={"Content-Type":"application/json"}),timeout=180) as response:
        response.read()
for n in map(int,sys.argv[3:] or ["50","8900","16300","30000"]):
 for i in range(int(sys.argv[2])):
    msg=f'{n}-{i} '+ " test"*n + " 日本語で日本の四季について詳しく説明してください。"
    u={}
    data=dict(model="qwen4-35b-a3b-compact",messages=[dict(role="user",content=msg)],temperature=0,max_tokens=512,reasoning_effort="off",stream=True,stream_options=dict(include_usage=True))
    req=urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    start=time.monotonic()
    first=None
    out=''
    with urllib.request.urlopen(req,timeout=900) as r:
        for line in r:
            if not line.startswith(b'data: ') or b'[DONE]' in line:continue
            e=json.loads(line[6:])
            if e.get('usage'):u=e['usage']
            for c in e.get('choices',[]):
                x=c.get('delta',{}).get('content') or ''
                if x and first is None:first=time.monotonic()
                out+=x
    end=time.monotonic()
    print(json.dumps(dict(n=n,i=i,first=round(first-start,2) if first else None,speed=round((u['completion_tokens']-1)/(end-first),2) if first and u.get('completion_tokens') else None,usage=u,swap=subprocess.getoutput('sysctl vm.swapusage'),out=out),ensure_ascii=False),flush=True)
