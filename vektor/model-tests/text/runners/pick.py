"""Picks the text models of a run from the Hub into models.tsv: the most downloaded with an .onnx file that no run before tried,
few from one owner, more than are run, since some turn out too large. Columns: group, task, repo, model type, pooling."""
import json,re,sys,urllib.request,pathlib,concurrent.futures as cf
REPO=pathlib.Path(sys.argv[1]); OUT=pathlib.Path(sys.argv[2])
WANT=[("embed","sentence-similarity",70),("embed","feature-extraction",60),("classify","text-classification",60),("tokens","token-classification",28),
      ("classify","zero-shot-classification",10),("mask","fill-mask",20),("answer","question-answering",14),("classify","text-ranking",14)]
tried=set(re.findall(r"\[[x!\-]\] (\S+/\S+)",(REPO/"vektor/ONNX_MODELS.txt").read_text()))
for f in (REPO/"vektor/model-tests").rglob("models.tsv"):
    for l in f.read_text().splitlines(): tried|={c for c in l.split("\t") if re.fullmatch(r"[\w.-]+/[\w.-]+",c)}
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"model-test"}),timeout=60) as r: return json.loads(r.read()),r.headers.get("Link","")
seen=set(tried); rows=[]; owners={}
for group,task,n in WANT:
    took=0; url=f"https://huggingface.co/api/models?pipeline_tag={task}&filter=onnx&sort=downloads&direction=-1&limit=200&expand[]=siblings&expand[]=config&expand[]=gated&expand[]=downloads"
    for page in range(4):
        ms,link=get(url)
        for m in ms:
            repo=m["id"]; o=repo.split("/")[0]; files=[s["rfilename"] for s in m.get("siblings",[])]
            if took>=n: break
            if repo in seen or m.get("gated") or not any(f.endswith(".onnx") for f in files): continue
            if owners.get((o,task),0)>=max(6,n//4): continue
            seen.add(repo); owners[(o,task)]=owners.get((o,task),0)+1; took+=1
            rows.append([group,task,repo,(m.get("config") or {}).get("model_type") or "-",any(f=="1_Pooling/config.json" for f in files),m.get("downloads",0)])
        nxt=re.search(r'<([^>]+)>; rel="next"',link)
        if took>=n or not nxt: break
        url=nxt[1]
    print(task,took)
def pool(r):
    if not r[4]: return "mean"
    try:
        c,_=get(f"https://huggingface.co/{r[2]}/resolve/main/1_Pooling/config.json")
        return "cls" if c.get("pooling_mode_cls_token") else "last" if c.get("pooling_mode_lasttoken") else "mean"
    except Exception: return "mean"
with cf.ThreadPoolExecutor(8) as ex: ps=list(ex.map(pool,rows))
OUT.write_text("".join("\t".join([r[0],r[1],r[2],r[3],p,str(r[5])])+"\n" for r,p in zip(rows,ps)))
print(len(rows),"picked,",len(tried),"tried before")
