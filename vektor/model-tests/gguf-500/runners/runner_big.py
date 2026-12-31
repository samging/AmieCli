"""models.tsv through vektor, several at a time: import, test.kts, ref.py, then the model is deleted. One JSON line a model in
results_g.jsonl, everything it printed in logs/<repo>/. Usage: runner.py WORKERS MODELS.tsv HOW_MANY [VEKTOR]"""
import json,os,re,shutil,signal,subprocess,sys,threading,time,pathlib
S=pathlib.Path(__file__).resolve().parent; N=int(sys.argv[1]); LIST=sys.argv[2]; MANY=int(sys.argv[3]); B=os.path.expanduser(sys.argv[4] if len(sys.argv)>4 else "~/.local/bin/vektor")
OUT=pathlib.Path(os.environ.get("OUT",S/"results_g.jsonl")); LOG=pathlib.Path(os.environ.get("LOGS",S/"logs_g")); LOG.mkdir(exist_ok=True); PY=str(S/"ref/bin/python")
ONE_GB=float(os.environ.get("ONE_GB","7.5")); low=[0]; WAIT=float(os.environ.get("WAIT","600")); DISKX=float(os.environ.get("DISKX","5.3")); ALL_GB=float(os.environ.get("ALL_GB","5")); DISK=5e9; LEVEL=int(os.environ.get("LEVEL","30")); MAX_MB=float(os.environ.get("MAX_MB","700"))
LOCK=S/f"{os.environ.get('W','g')}.lock"
if LOCK.exists() and subprocess.run(["ps","-p",LOCK.read_text().strip() or "0"],capture_output=True).returncode==0: sys.exit(f"another runner has {LOCK.stem}0..: give W another letter")
LOCK.write_text(str(os.getpid()))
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
        p=subprocess.Popen(["nice","-n","5"]+cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=str(S)); t0=time.time(); peak=0; why=""; least=1e18; n=0; lv=100
        while p.poll() is None:
            g,t=tree(p.pid); peak=max(peak,g); least=min(least,shutil.disk_usage("/System/Volumes/Data").free); n+=1
            if n%4==0: lv=int(subprocess.run(["sysctl","-n","kern.memorystatus_level"],capture_output=True,text=True).stdout or 100); low[0]=low[0]+1 if lv<15 else 0
            if g>ONE_GB: why=f"guard: memory reached {ONE_GB} GB"
            elif low[0]>=3: why=f"guard: the Mac had {lv}% of its memory left"; low[0]=0
            elif shutil.disk_usage("/System/Volumes/Data").free<DISK: why="guard: free disk under 5 GB"
            elif time.time()-t0>secs: why=f"guard: no end after {secs} s"
            if why:
                for x in reversed(t):
                    try: os.kill(x,signal.SIGKILL)
                    except ProcessLookupError: pass
                p.wait(); break
            time.sleep(.5)
    return dict(code=p.returncode,peak_gb=round(peak,2),secs=round(time.time()-t0,1),why=why,least_free_gb=round(least/1e9,1)),open(log,errors="replace").read()
BUSY=re.compile(r"turning requests away|too many came|\b429\b",re.I); calm=[0.0]
def hub(cmd,log,secs):
    """A command that asks the Hub: when it turns requests away every worker waits, and the command runs again"""
    for tries in range(14):
        while time.time()<calm[0]: time.sleep(2)
        g,t=run(cmd,log,secs)
        if not BUSY.search(t): return g,t
        with cv: calm[0]=max(calm[0],time.time()+75)
    return g,t
def room(params):
    """Waits until the disk holds what this model needs on its way (GGUF, unpacked weights, .pt2, .pte) and macOS has memory to give"""
    while not stop.is_set():
        level=int(subprocess.run(["sysctl","-n","kern.memorystatus_level"],capture_output=True,text=True).stdout or 100)
        if shutil.disk_usage("/System/Volumes/Data").free>DISK+params*DISKX and level>=LEVEL: return
        time.sleep(10)
def said(txt):
    d={}
    for l in txt.splitlines():
        if l.startswith("@@\t"): _,k,v=(l.split("\t",2)+["",""])[:3]; d.setdefault(k,v)
    return d
def one(w,r):
    repo,arch,params=r[0],r[1],float(r[2]); nm=re.sub(r"[^a-z0-9]+","-",repo.lower())[:60].strip("-"); L=LOG/repo.replace("/","__"); L.mkdir(exist_ok=True); amp=w/"amp"
    res=dict(repo=repo,arch=arch,params=params); need=min(float(os.environ.get('EACH','99')),1.5+params/1e9*4)
    room(params)
    env_mc=str(w/"mc"); os.makedirs(env_mc,exist_ok=True)
    try:
        for tries in range(3):
            if len(r)>3 and r[3] and (S/"local"/r[3]).is_file():
                (amp/"models/gguf"/nm).mkdir(parents=True,exist_ok=True); os.link(S/"local"/r[3],amp/"models/gguf"/nm/r[3]); g={"code":0,"local":True}; t=""; f=[amp/"models/gguf"/nm/r[3]]; break
            g,t=hub([B,"--amp",str(amp),"hf","import",repo,"--model-name",nm]+(["--take",r[3]] if len(r)>3 and r[3] else []),L/"import.log",3600); res["import"]=g
            f=sorted((amp/"models/gguf"/nm).rglob("*.gguf")) if (amp/"models/gguf"/nm).is_dir() else []
            if f and g["code"]==0: break
            time.sleep(10*(tries+1))
        if not f: res.update(stage="import",error=g["why"] or " ".join(x for x in t.splitlines() if x.strip())[-400:]); return res
        res["file"]=f[0].name; res["mb"]=round(f[0].stat().st_size/1e6)
        with cv:
            while sum(held.values())+need>ALL_GB and held: cv.wait(5)
            held[w.name]=need
        room(params*.88)
        g,t=run([B,"--amp",str(amp),str(S/"g.kts"),nm],L/"test.log",7200); res["test"]=g; res["said"]=said(t)
        m=re.search(r"initModelOptimized: [^:]+: (.*converted in [^\n]*)",t); res["converted"]=m[1] if m else ""
        res["warning"]="; ".join(x for x in t.splitlines() if "warning:" in x)[:300]
        if "END" not in res["said"]: res.update(stage="test",error=g["why"] or f"ended with {g['code']}: "+" ".join(x for x in t.splitlines() if x.strip())[-400:])
        d=amp/"models/ptdPte"/nm
        if list(d.glob("*.pte")):
            (w/"dump").mkdir(exist_ok=True)
            g,t=run(["scratch/env/bin/python","-I",str(S/"pteside_big.py"),str(d),str(w/"dump"),str(S/"texts.json")],L/"pte.log",1200)
            if g["code"]!=0: res["said"]["LC-OUT"]="ERR pte side "+t.strip()[-200:]; return res
            g,t=run(["scratch/lcpp/bin/python","-I",str(S/"lcside.py"),str(f[0]),str(w/"dump"),str(S/"texts.json")],L/"lcpp.log",1200); res["said"]|=said(t)
            if g["code"]!=0: res["said"]["LC-OUT"]="ERR llama.cpp "+t.strip()[-200:]
    finally:
        with cv: held.pop(w.name,None); cv.notify_all()
    return res
rows=[l.rstrip("\n").split("\t") for l in open(LIST) if l.strip()]; done=[json.loads(l) for l in open(OUT)] if OUT.exists() else []
counted=sum(d.get("stage")!="size" for d in done); names={d["repo"] for d in done}; rows=[r for r in rows if r[0] not in names]; rows.reverse(); busy=0; again=set()
def work(i):
    global counted,busy
    w=S/f"{os.environ.get('W','g')}{i}"; shutil.rmtree(w,ignore_errors=True); (w/"amp").mkdir(parents=True)
    while not stop.is_set():
        with cv:
            while counted+busy>=MANY and busy and counted<MANY and rows: cv.wait(5)
            if counted>=MANY or not rows: break
            r=rows.pop(); busy+=1
        t1=time.time()
        while shutil.disk_usage("/System/Volumes/Data").free<=DISK+float(r[2])*DISKX and time.time()-t1<WAIT: time.sleep(10)
        if time.time()-t1>=WAIT:
            print(time.strftime("%H:%M:%S"),"no room on the disk, left for later:",r[0],f"needs {(DISK+float(r[2])*DISKX)/1e9:.0f} GB free",flush=True)
            with cv: busy-=1; cv.notify_all()
            continue
        t0=time.time()
        try: res=one(w,r)
        except Exception as e: res=dict(repo=r[0],stage="harness",error=repr(e))
        res["secs"]=round(time.time()-t0,1)
        for p in ("amp/models","amp/cache","dump","mc"): shutil.rmtree(w/p,ignore_errors=True)
        if ("free disk" in json.dumps(res) or "of its memory left" in json.dumps(res)) and r[0] not in again:
            print(time.strftime("%H:%M:%S"),"stopped by the guard for the disk or the Mac's memory, once more at the end:",r[0],flush=True)
            with cv: again.add(r[0]); rows.insert(0,r); busy-=1; cv.notify_all()
            for p in ("amp/models","amp/cache","dump","mc"): shutil.rmtree(w/p,ignore_errors=True)
            continue
        with cv:
            busy-=1; counted+=res.get("stage")!="size"
            with open(OUT,"a") as f: f.write(json.dumps(res,ensure_ascii=False)+"\n")
            bad=[k for k,v in res.get("said",{}).items() if v.startswith("ERR")]
            print(time.strftime("%H:%M:%S"),f"{counted}/{MANY}",r[0],res.get("stage") or "ran",",".join(bad),f"{res.get('mb',0):.0f}MB {res['secs']:.0f}s free {shutil.disk_usage('/System/Volumes/Data').free/1e9:.0f}GB",flush=True); cv.notify_all()
    shutil.rmtree(w,ignore_errors=True)
ts=[threading.Thread(target=work,args=(i,)) for i in range(N)]
for t in ts: t.start()
for t in ts: t.join()
print("DONE" if not stop.is_set() else "STOPPED: disk",f"{(time.time()-t00)/60:.1f} min",flush=True)
