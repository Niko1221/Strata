import json,csv
from pathlib import Path
lines=Path('compare.log').read_text().splitlines()
rows=[json.loads(l[4:]) for l in lines if l.startswith('OBS ')]
runs=['old1','new1','new2','old2']
with open('compare.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for run in runs:
    subset=[r for r in rows if r['run']==run]
    if not subset:continue
    first=subset[0]
    print(run,'READY',first['ready_s'],'launch to first',first['launch_first_s'],'first request',first['ttft_ms'])
    for row in subset:
        print(row['case'],row['reuse'],row['ttft_ms'],row['total_ms'],row['decode_ms'])
for i in '12':
    for r in rows:
        if r['run']!='old'+i:continue
        entry=next((e for e in rows if e['run']=='new'+i and e['case']==r['case']),None)
        if entry and entry['tokens']!=r['tokens']:print('DIFFERENCE',i,r['case'],r['tokens'],entry['tokens'])
print('comparisons',sum(l.startswith('COMPARE ') for l in lines),'same',sum(l.startswith('COMPARE ') and ' True ' in l for l in lines))
