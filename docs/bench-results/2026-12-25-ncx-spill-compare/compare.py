import time,sys,subprocess,threading,queue,tempfile,json,os,hashlib
from pathlib import Path
clock=time.monotonic
def run(label,exe,flags,work):
    q=queue.Queue()
    print('Starting',label,exe,flush=True)
    started=clock()
    with subprocess.Popen([exe]+flags,stdin=subprocess.PIPE,stdout=subprocess.PIPE,universal_newlines=True) as p:
        def pump():
            for l in p.stdout: q.put((clock(),l.strip()))
            q.put((clock(),None))
        reader=threading.Thread(target=pump,daemon=True)
        reader.start()
        def receive():
            t,line=q.get(timeout=900)
            if line is None or line.startswith('ERR'): raise RuntimeError((p.poll(),line))
            return t,line
        try:
            while True:
                t,line=receive()
                print(label,line,flush=True)
                if line.startswith('READY '): break
            ready=t-started
            for name,ids in work:
                tokens=[]
                resume=0
                start=clock()
                p.stdin.write('GEN 4 temperature=0 '+ids+'\n')
                p.stdin.flush()
                while True:
                    t,line=receive()
                    if line.startswith('RESUME '):resume=int(line.split()[1])
                    if line.startswith('T '):
                        if not tokens:first=t
                        tokens.append(int(line.split()[1]))
                    if line.startswith('DONE '):break
                d=line.split()
                assert len(tokens)==int(d[1])==4 and int(d[8])==resume
                row=dict(run=label,case=name,n=int(d[2]),ready_s=round(ready,3),reuse=resume,pp_ms=float(d[3]),decode_ms=float(d[4]),ttft_ms=round(1000*(first-start),1),total_ms=round(1000*(t-start),1),launch_first_s=round(first-started,3),tokens=tokens)
                print('OBS',json.dumps(row),flush=True)
                rows.append(row)
            stop=clock()
            p.stdin.write('QUIT\n');p.stdin.flush()
            assert p.wait(timeout=120)==0
            print(label,'shutdown_s',round(clock()-stop,3),flush=True)
        finally:
            if p.poll() is None:p.kill()
            reader.join(timeout=5)
def csv(n,base):return ','.join(str(base+i%2000) for i in range(n))
rows=[]
with tempfile.TemporaryDirectory(prefix='compare-') as root:
    flags=['serve','--model',sys.argv[1],'--ctx','262272','--conversation-cache-mib','4096','--conversation-cache-slots','1','--conversation-cache-min-tokens','1024','--conversation-spill-dir',root,'--conversation-spill-mib','16384','--conversation-spill-persist','--conversation-spill-idle-s','0','--dmtp5',sys.argv[2]]
    print('ARGS',flags,flush=True)
    old='./ncx-464a7bde8'
    new='./ncx'
    def suite(offset):
        a=csv(8192,3000+offset)
        b=csv(32768,6000+offset)
        return [('A',a),('B',b),('RAM',a+',42'),('pinned',b+',42'),('C',csv(8192,12000+offset)),('D',csv(200,23000+offset)),('evicted',b+',42')]
    cold=suite(32)
    warm=[('restart',cold[-1][1]+',43')]+suite(64)
    for label,exe,work in [('old1',old,cold),('new1',new,cold),('new2',new,warm),('old2',old,warm)]:
        run(label,exe,flags,work)
        print('files',label,[(x.name,x.stat().st_size) for x in Path(root).rglob('*.bin')],flush=True)
    for i in ('1','2'):
        for a in [r for r in rows if r['run']=='old'+i]:
            b=next(r for r in rows if r['run']=='new'+i and r['case']==a['case'])
            print('COMPARE',i,a['case'],a['tokens']==b['tokens'],a['reuse'],b['reuse'],a['total_ms'],b['total_ms'],flush=True)
