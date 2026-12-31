"""models.tsv through vektor, several at a time: import, test.kts, ref.py, then the model is deleted. One JSON line a model in
results.jsonl, everything it printed in logs/<repo>/. Usage: runner.py WORKERS MODELS.tsv HOW_MANY [VEKTOR]"""
import json,os,re,shutil,signal,subprocess,sys,threading,time,pathlib
S=pathlib.Path(__file__).resolve().parent; N=int(sys.argv[1]); LIST=sys.argv[2]; MANY=int(sys.argv[3]); B=os.path.expanduser(sys.argv[4] if len(sys.argv)>4 else "~/.local/bin/vektor")
OUT=pathlib.Path(os.environ.get("OUT",S/"results.jsonl")); LOG=pathlib.Path(os.environ.get("LOGS",S/"logs")); LOG.mkdir(exist_ok=True); PY=str(S/"ref/bin/python")
ONE_GB=6; ALL_GB=7.5; DISK=5e9; MAX_MB=700
cv=threading.Condition(); stop=threading.Event(); held={}; counted=0; t00=time.time()
def tree(root):
    kids={}; rss={}
    for l in subprocess.run(["ps","-Ao","pid=,ppid=,rss="],capture_output=True,text=True).stdout.splitlines():
        p,q,r=map(int,l.split()); kids.setdefault(q,[]).append(p); rss[p]=r
    t=[root]
    for p in t: t+=kids.get(p,[])
    return sum(rss.get(p,0) for p in t)/1048576,t
def run(cmd,log,secs):
    with open(log,"w") as f:
        p=subprocess.Popen(["nice","-n","5"]+cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=str(S)); t0=time.time(); peak=0; why=""
        while p.poll() is None:
            g,t=tree(p.pid); peak=max(peak,g)
            if g>ONE_GB: why=f"guard: memory reached {ONE_GB} GB"
            elif shutil.disk_usage("/System/Volumes/Data").free<DISK: why="guard: free disk under 5 GB"; stop.set()
            elif time.time()-t0>secs: why=f"guard: no end after {secs} s"
            if why:
                for x in reversed(t):
                    try: os.kill(x,signal.SIGKILL)
                    except ProcessLookupError: pass
                p.wait(); break
            time.sleep(.5)
    return dict(code=p.returncode,peak_gb=round(peak,2),secs=round(time.time()-t0,1),why=why),open(log,errors="replace").read()
BUSY=re.compile(r"turning requests away|too many came|\b429\b",re.I); calm=[0.0]
def hub(cmd,log,secs):
    """A command that asks the Hub: when it turns requests away every worker waits, and the command runs again"""
    for tries in range(14):
        while time.time()<calm[0]: time.sleep(2)
        g,t=run(cmd,log,secs)
        if not BUSY.search(t): return g,t
        with cv: calm[0]=max(calm[0],time.time()+75)
    return g,t
def said(txt):
    d={}
    for l in txt.splitlines():
        if l.startswith("@@\t"): _,k,v=(l.split("\t",2)+["",""])[:3]; d.setdefault(k,v)
    return d
def one(w,r):
    group,task,repo,mtype,pool,dl=r[:6]; nm=re.sub(r"[^a-z0-9]+","-",repo.lower())[:60].strip("-"); L=LOG/repo.replace("/","__"); L.mkdir(exist_ok=True); amp=w/"amp"
    res=dict(repo=repo,group=group,task=task,type=mtype,pooling=pool,mb=0)
    mb=float(r[6]) if len(r)>6 and r[6] else 0
    res["mb"]=round(mb,1)
    if not mb:
        g,t=hub([B,"--amp",str(amp),"hf","info",repo],L/"info.log",90)
        mb=sum(float(v)*dict(KB=1/1024,MB=1,GB=1024)[u] for v,u in re.findall(r"\(([\d.]+) (KB|MB|GB)[^\n]*<- (?:what import takes|with it)",t)); res["mb"]=round(mb,1)
    if not mb: res.update(stage="info",error=g["why"] or " ".join(t.split())[-400:]); return res
    if mb>MAX_MB: res.update(stage="size",error=f"the import takes {mb:.0f} MB, over {MAX_MB}"); return res
    need=.8+mb/1024*3
    with cv:
        while sum(held.values())+need>ALL_GB and held: cv.wait(5)
        held[w.name]=need
    try:
        for tries in range(3):
            g,t=hub([B,"--amp",str(amp),"hf","import",repo,"--model-name",nm],L/"import.log",900); res["import"]=g
            home=next((d for d in (amp/"models").glob(f"*/{nm}") if d.is_dir()),None)
            if home and list(home.rglob("*.onnx")) and g["code"]==0: break
            if not re.search(r"timed? ?out|reset|50[0234]|EOF|closed",t,re.I): break
            time.sleep(10*(tries+1))
        if not home or g["code"]!=0: res.update(stage="import",error=g["why"] or " ".join(x for x in t.splitlines() if x.strip())[-500:]); return res
        shutil.rmtree(w/"dump",ignore_errors=True)
        g,t=run([B,"--amp",str(amp),"-v",str(S/"test.kts"),nm,group,pool,str(home),str(w/"dump"),str(S/"texts.tsv")],L/"test.log",420); res["test"]=g; res["said"]=said(t)
        if "END" not in res["said"]: res.update(stage="test",error=g["why"] or f"ended with {g['code']}: "+" ".join(x for x in t.splitlines() if x.strip())[-500:])
        if (w/"dump/meta.json").exists():
            g,t=run([PY,"-I",str(S/"ref.py"),str(home),str(w/"dump"),group],L/"ref.log",240); res["ref"]=g; res["said"]|=said(t)
            if g["code"]!=0: res["said"]["REF-RUN"]="ERR "+(g["why"] or t.strip()[-400:])
    finally:
        with cv: held.pop(w.name,None); cv.notify_all()
    return res
rows=[l.rstrip("\n").split("\t") for l in open(LIST) if l.strip()]; done=[json.loads(l) for l in open(OUT)] if OUT.exists() else []
counted=sum(d.get("stage")!="size" for d in done); names={d["repo"] for d in done}; rows=[r for r in rows if r[2] not in names]; rows.reverse(); busy=0
def work(i):
    global counted,busy
    w=S/f"{os.environ.get('W','w')}{i}"; shutil.rmtree(w,ignore_errors=True); (w/"amp").mkdir(parents=True)
    while not stop.is_set():
        with cv:
            while counted+busy>=MANY and busy and counted<MANY and rows: cv.wait(5)
            if counted>=MANY or not rows: break
            r=rows.pop(); busy+=1
        t0=time.time()
        try: res=one(w,r)
        except Exception as e: res=dict(repo=r[2],group=r[0],task=r[1],type=r[3],stage="harness",error=repr(e))
        res["secs"]=round(time.time()-t0,1)
        for p in ("amp/models","amp/cache","dump"): shutil.rmtree(w/p,ignore_errors=True)
        with cv:
            busy-=1; counted+=res.get("stage")!="size"
            with open(OUT,"a") as f: f.write(json.dumps(res,ensure_ascii=False)+"\n")
            bad=[k for k,v in res.get("said",{}).items() if v.startswith("ERR")]
            print(time.strftime("%H:%M:%S"),f"{counted}/{MANY}",r[2],res.get("stage") or "ran",",".join(bad),f"{res.get('mb',0):.0f}MB {res['secs']:.0f}s free {shutil.disk_usage('/System/Volumes/Data').free/1e9:.0f}GB",flush=True); cv.notify_all()
    shutil.rmtree(w,ignore_errors=True)
ts=[threading.Thread(target=work,args=(i,)) for i in range(N)]
for t in ts: t.start()
for t in ts: t.join()
print("DONE" if not stop.is_set() else "STOPPED: disk",f"{(time.time()-t00)/60:.1f} min",flush=True)
