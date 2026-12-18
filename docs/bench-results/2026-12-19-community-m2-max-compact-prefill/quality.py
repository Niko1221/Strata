import json,urllib.request,time
def call(name,prompt,effort='none',limit=160,**kwargs):
    payload=dict(model='qwen4-35b-a3b-compact',input=prompt,reasoning={'effort':effort},max_output_tokens=limit,temperature=0,**kwargs)
    req=urllib.request.Request('http://127.0.0.1:8080/v1/responses',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    start=time.monotonic()
    with urllib.request.urlopen(req,timeout=180) as r:
        response=json.load(r)
    output=response.get('output',[])
    text=''.join(c.get('text','') for item in output if item['type']=='message' for c in item.get('content',[]) if c.get('type')=='output_text')
    calls=[dict(name=item.get('name'),arguments=item.get('arguments')) for item in output if item['type']=='function_call']
    result=dict(name=name,effort=effort,status=response.get('status'),text=text,calls=calls,usage=response.get('usage'),seconds=round(time.monotonic()-start,2))
    print(json.dumps(result,ensure_ascii=False),flush=True)
call('Japanese','日本語だけで、春と秋の違いを二文で説明してください。')
call('Python','Pythonで整数を二乗する関数を書いてください。コードだけを出力してください。')
call('tool','東京の気温をget_weatherツールで調べてください。',tools=[dict(type='function',name='get_weather',description='気温を調べる',parameters=dict(type='object',properties={'city':{'type':'string'}},required=['city']))])
call('Japanese high','日本語だけで、春と秋の違いを二文で説明してください。',effort='high',limit=1000)
call('logic high','日本語で答えてください。赤い箱に5個、青い箱に7個のりんごがあります。赤い箱から2個を青い箱に移したあと、青い箱から3個を取り出します。両方の箱に残る数を説明してください。',effort='high',limit=1000)
