# Reconstruct the synthetic prompt without model or network access.
import argparse,json,random
from pathlib import Path
def prompt(seed, output, rows):
 s=seed*100000+output
 r=random.Random(s)
 places=['Harbour','Cedar','Orchard','River','Maple']
 head=f'Sample {s}. Read the closed inventory below and follow the final instruction.\n'
 lines=[f'Inventory row {i:05d}: site {r.choice(places)} receives {r.randrange(50,650)} books and {r.randrange(1,120)} notebooks. Next delivery is {r.randrange(200,850)} books. Archive routine verified inventory entries.\n' for i in range(rows)]
 tail='\nWrite at least 250 distinct numbered inventory control checks in English, with a reason and a concrete example for every check. Start immediately at item 1; keep the list going.\n1.'
 return head+''.join(lines)+tail
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--run',required=True)
 p.add_argument('--model',required=True,help='Your local model alias')
 a=p.parse_args()
 d=json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))
 row=next(x for x in d['pairs'] if x['run']==a.run)
 body=dict(model=a.model,messages=[dict(role='user',content=prompt(row['seed'],row['requested_output_tokens'],row['inventory_rows']))],max_tokens=row['requested_output_tokens'],temperature=0,seed=row['seed'],reasoning_effort='high',stream=True,stream_options={'include_usage':True})
 print(json.dumps(body))
