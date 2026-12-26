import json,csv,statistics,re
from pathlib import Path
lines=Path('versus.log').read_text().splitlines()
rows=[json.loads(l[4:]) for l in lines if l.startswith('OBS ')]
if not rows:quit()
with open('versus.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]))
 w.writeheader();w.writerows(rows)
def get(kind,case):
 return [r for r in rows if r['run'][:-1]==kind and r['case']==case]
kinds=['pr','port','ours']
for kind in kinds:
 for n in '12':
  rr=[r for r in rows if r['run']==kind+n]
  if not rr:continue
  print(kind+n,rr[0]['ready_s'],rr[0]['launch_first_s'],len(rr),round(sum(r['total_ms'] for r in rr),1))
for case in ['A','B','RAM','pinned','C','D','evicted','restart']:
 print(case,[(k,[r['reuse'] for r in get(k,case)],[r['total_ms'] for r in get(k,case)],round(statistics.mean(r['total_ms'] for r in get(k,case)),2)) for k in kinds if get(k,case)])
for kind in ['pr','port']:
 tests=[l for l in lines if l.startswith('COMPARE '+kind+' ')]
 print(kind,'matches',sum(' True ' in l for l in tests),'out of',len(tests))
for line in lines:
 if 'shutdown_s' in line or 'FAIL ' in line or 'False ' in line: print(line)
