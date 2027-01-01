"""models.tsv through vektor: import, initModel + inference(photo) + tensors, initModelOptimized; peak RAM kept, then the model deleted."""
import json,os,re,shutil,signal,subprocess,sys,threading,time,queue,pathlib
S=pathlib.Path('scratch/vision'); N=int(sys.argv[1]); LIST=sys.argv[2]
OUT=S/'results.jsonl'; LOG=S/'logs'; LOG.mkdir(exist_ok=True)
PH=sorted(map(str,(S/'photos').glob('*.jpg'))); PY=str(S/'conv/AOTI4onnx/.venv/bin/python')
RAM=6*1024*1024; DISK=3*1024**3; BIGMB=130; big=threading.Lock(); wl=threading.Lock(); stop=threading.Event()
def tree_rss(root):
    kids={}; rss={}
    for l in subprocess.run(['ps','-Ao','pid=,ppid=,rss='],capture_output=True,text=True).stdout.splitlines():
        p,q,r=map(int,l.split()); kids.setdefault(q,[]).append(p); rss[p]=r
    t=[root]; 
    for p in t: t+=kids.get(p,[])
    return sum(rss.get(p,0) for p in t),t
def run(cmd,env,log,secs):
    with open(log,'w') as f:
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=str(S)); t0=time.time(); peak=0; why=''
        while p.poll() is None:
            r,t=tree_rss(p.pid); peak=max(peak,r)
            if r>RAM: why='guard: RAM reached 6 GB'
            elif shutil.disk_usage('/System/Volumes/Data').free<DISK: why='guard: free disk under 3 GB'; stop.set()
            elif time.time()-t0>secs: why=f'guard: no end after {secs} s'
            if why:
                for x in reversed(t):
                    try: os.kill(x,signal.SIGKILL)
                    except ProcessLookupError: pass
                p.wait(); break
            time.sleep(.5)
    return dict(peak_gb=round(peak/1048576,2),secs=round(time.time()-t0,1),why=why),open(log,errors='replace').read()
def parse(txt):
    d={}
    for l in txt.splitlines():
        if l.startswith('@@\t'): _,k,v=(l.split('\t',2)+[''])[:3]; d[k]=v
    m=re.search(r'runs on ONNX Runtime, not ExecuTorch: (.*?)(?=\n(?:@@|initModel:|main\.kts)|\Z)',txt,re.S)
    if m: d['reason']=re.sub(r'\s*\n\s*',' | ',m.group(1))[:1500]
    m=re.search(r'pte \+ ptd \(pt2Topte, \w+\), inputs (.*)',txt)
    if m: d['planned']=m.group(1)[:200]
    e=[l for l in txt.splitlines() if l.startswith('main.kts') or 'ERROR' in l[:20]]
    if e and not any(k in d for k in('INITMOD','OPTIM','SHAPED')): d['script_error']=e[0][:400]
    return d
def clean(w):
    for p in ('models','cache/checks'): shutil.rmtree(w/'amp'/p,ignore_errors=True)
    for p in ('mc','ref'): shutil.rmtree(w/p,ignore_errors=True)
def one(w,row):
    task,fam,repo,fp,mb,_=row; nm=re.sub(r'[^a-z0-9]+','-',repo.split('/')[1].lower()).strip('-')[:40]; L=LOG/repo.replace('/','__'); L.mkdir(exist_ok=True)
    env=dict(os.environ,MC=str(w/'mc')); res=dict(repo=repo,task=task,family=fam,fp32_file=fp,fp32_mb=float(mb),variants={}); amp=str(w/'amp'); A=[str(S/'run_vektor.sh'),'--amp',amp]
    def variant(tag,take):
        r={}; g,t=run(A+['hf','import',repo,'--model-name',nm]+(['--take',take] if take else []),env,L/f'{tag}-import.log',400); r['import']=g
        d=w/'amp/models/onnx'/nm; f=sorted(d.rglob('*.onnx')) if d.is_dir() else []
        if not f: r['import']['error']=(t.strip().splitlines() or ['?'])[-1][:300]; return r
        r['file']=str(f[0].relative_to(d)); r['mb']=round(sum(x.stat().st_size for x in d.rglob('*') if x.is_file())/1e6,1)
        shutil.rmtree(w/'ref',ignore_errors=True); g,t=run([PY,'-I',str(S/'ref.py'),str(d),str(w/'ref')]+PH,env,L/f'{tag}-ref.log',200)
        m=re.search(r'^REF (.*)',t,re.M)
        if not m: r['ref']=dict(error=t.strip()[-300:]+g['why']); 
        else: r['ref']=json.loads(m.group(1))
        if not (w/'ref/manifest.tsv').exists() :
            g,t=run(A+['-c',f'println("@@\\tINITMOD\\t"+runCatching {{ initModel("{nm}").inputs }})'],env,L/f'{tag}-ort.log',200); r['ort']={**g,**parse(t)}; return r
        for md in ('ort','optim','shaped'):
            if md=='shaped' and r['optim'].get('OPTIM','').startswith('EXECUTORCH'): break
            g,t=run(A+[str(S/'one.kts'),nm,str(w/'ref'),','.join(PH),md,str(d)],env,L/f'{tag}-{md}.log',480); r[md]={**g,**parse(t)}
        return r
    try:
        res['variants']['default']=v=variant('default',None)
        et=any(v.get(m,{}).get(k,'').startswith('EXECUTORCH') for m,k in(('optim','OPTIM'),('shaped','SHAPED')))
        if v.get('file') and v['file']!=fp and not et:
            clean(w); res['variants']['fp32']=variant('fp32',fp)
    except Exception as e: res['harness_error']=repr(e)
    finally: clean(w)
    res['peak_gb']=max([x.get('peak_gb',0) for v in res['variants'].values() for x in v.values() if isinstance(x,dict)] or [0])
    with wl:
        with open(OUT,'a') as f: f.write(json.dumps(res)+'\n')
        s=' '.join(f"{t}:{(v.get('ort',{}).get('INITMOD') or v.get('ort',{}).get('script_error') or v.get('import',{}).get('error') or '?')[:3]}/{(v.get('optim',{}).get('OPTIM') or '-')[:4]}/{(v.get('shaped',{}).get('SHAPED') or '-')[:4]}" for t,v in res['variants'].items())
        print(time.strftime('%H:%M:%S'),repo,s,f"peak {res['peak_gb']}GB free {shutil.disk_usage('/System/Volumes/Data').free/1e9:.1f}GB",flush=True)
done={json.loads(l)['repo'] for l in open(OUT)} if OUT.exists() else set()
q=queue.Queue(); rows=[l.rstrip('\n').split('\t') for l in open(LIST)]; rows=[r for r in rows if r[2] not in done]
for r in sorted(rows,key=lambda r:float(r[4])>BIGMB): q.put(r)
def work(i):
    w=S/f'w{i}'; (w/'amp').mkdir(parents=True,exist_ok=True); clean(w)
    while not stop.is_set():
        try: r=q.get_nowait()
        except queue.Empty: return
        if float(r[4])>BIGMB:
            with big: one(w,r)
        else: one(w,r)
ts=[threading.Thread(target=work,args=(i,)) for i in range(N)]; [t.start() for t in ts]; [t.join() for t in ts]; print('DONE',flush=True)
