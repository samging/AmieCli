"""The runs as one table: the last run of a model (and of its file) counts. python3 collect.py OUT"""
import json,sys,re,pathlib,collections
S=pathlib.Path('scratch/vision'); out=pathlib.Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
rows=[l.rstrip('\n').split('\t') for l in open(S/'models.tsv')]; got={}; peak=collections.Counter()
for d in ('','retest','yolotest','last','rest','restA','restB','restE','restC','restF','restG','restH','restI','restJ','restK'):
    f=S/d/'results.jsonl'
    if not f.exists(): continue
    for l in open(f):
        if 'guard: free disk' in l: continue
        r=json.loads(l); peak[r['repo']]=max(peak[r['repo']],r['peak_gb']); g=got.setdefault(r['repo'],{})
        for t,v in r['variants'].items():
            # An 8-bit file initModelOptimized left on ONNX Runtime by its rule keeps what was measured before the rule
            if 'computes in 8-bit integers, which ONNX Runtime runs' in json.dumps(v.get('optim') or {}) and t in g: continue
            # A run the guard stopped before initModel answered says nothing: the one before counts
            if (v.get('ort') or {}).get('why') and t in g: continue  # stopped by the guard
            if v.get('ort') or v.get('optim'): g[t]=v
def clean(s): return re.sub(r'\s+',' ',re.sub(r"Command '\[.*?\]'",'flatc',s or '')).replace('\t',' ')[:230]
def et(v):
    for m,k in (('optim','OPTIM'),('shaped','SHAPED')):
        x=v.get(m) or {}
        if x.get(k,'').startswith('EXECUTORCH'): return x
L=['\t'.join('repo task family file MB peak_GB initModel initModelOptimized ms_ort ms_executorch note'.split())]; n=collections.Counter()
for task,fam,repo,fp,mb,_ in rows:
    g=got.get(repo)
    if not g: n['not run']+=1; L.append('\t'.join([repo,task,fam,fp,mb,'','not run','not run','','',''])); continue
    v=next((g[t] for t in ('default','fp32') if t in g and et(g[t])),None); won=v is not None
    if v is None: v=next((g[t] for t in ('fp32','default') if t in g and str((g[t].get('ort') or {}).get('INITMOD')).startswith('OK')),list(g.values())[-1])
    ort=v.get('ort') or {}; x=et(v) or {}; ms=lambda s:(re.search(r'(\d+)ms',s or '') or [0,''])[1]
    ok=str(ort.get('INITMOD','')).startswith('OK'); n['initModel']+=ok; n['executorch']+=won
    refused=g.get('default') if won and v is g.get('fp32') else None
    note=clean((refused.get('optim') or {}).get('reason') or (refused.get('optim') or {}).get('why')) if refused else '' if won else clean((v.get('optim') or {}).get('reason') or (v.get('optim') or {}).get('why'))
    if refused: note=f"{refused.get('file','')}: {note or 'not converted'}"
    L.append('\t'.join(map(str,[repo,task,fam,v.get('file',''),v.get('mb',''),peak[repo],'ok' if ok else 'fail','ExecuTorch' if won else 'ONNX Runtime',ms(ort.get('RUN0')),ms(x.get('OPTIM-RUN0') or x.get('SHAPED-RUN0')),note])))
(out/'results.tsv').write_text('\n'.join(L)+'\n'); print(dict(n))
for l in L[1:]:
    c=l.split('\t')
    if c[7]!='ExecuTorch' or c[6]!='ok': print(c[0],c[3],c[5],c[6],c[7],c[10][:200])
