"""Writes the models whose answers are Python's (status OK) into vektor/ONNX_MODELS.txt and the site's data of its Valid models page.
Usage: publish.py RESULTS.tsv MODELS.tsv ONNX_MODELS.txt SITE_models.json"""
import sys,re,json,collections
res,models,listing,site=sys.argv[1:5]
rows=[l.rstrip("\n").split("\t") for l in open(res)][1:]
task={r[2]:r[1] for r in (l.rstrip("\n").split("\t") for l in open(models))}
NAMES=[("Embeddings",("feature-extraction","sentence-similarity")),("Classification and reranking",("text-classification","text-ranking","zero-shot-classification")),
 ("Named entities",("token-classification",)),("Masked words",("fill-mask",)),("Question answering",("question-answering",))]
good=[r for r in rows if r[4]=="OK"]; groups=[]
for title,tasks in NAMES:
    m=sorted(([r[0],task[r[0]]] for r in good if task[r[0]] in tasks),key=lambda x:x[0].lower())
    if m: groups.append((title,m))
assert sum(len(m) for _,m in groups)==len(good),{task[r[0]] for r in good}
ran=sum(r[6]=="OK" for r in rows)
head=f"TEXT MODELS {len(rows)} more, December 2026: every answer compared with Python's (onnxruntime, tokenizers) on the same file; model-tests/text"
s=open(listing).read(); s=re.sub(r"\nTEXT MODELS \d+ more.*?(?=\nTESTED )","",s,flags=re.S)
at=s.index("\nTESTED ")
part=["",head,f"  {ran} open, {len(good)} answer as Python does; the causes of the others are in model-tests/text/README.md",""]
for title,m in groups: part+=[f"  {title.lower()} ({len(m)})"]+[f"    [x] {n:<70} {t}" for n,t in m]
open(listing,"w").write(s[:at]+"\n".join(part)+"\n"+s[at:])
d=json.load(open(site))
section={"id":"text-models","short":"Text models","title":f"Tested text models (initModel): {len(good)} of {len(rows)}",
 "intro":["Each answer was compared with Python's on the same file: the token ids, the numbers, and the label, vector or word that comes out."],
 "groups":[{"title":f"{t} ({len(m)})","models":m} for t,m in groups]}
short={"onnx-redirect":"ONNX models","image-models":"Image models"}
d["sections"]=[{"id":x["id"],"short":x.get("short") or short[x["id"]],**{k:v for k,v in x.items() if k not in("id","short")}} for x in d["sections"] if x["id"]!="text-models"]
d["sections"].insert(1,section)
raw=open(site).read(); indent=2 if raw.startswith("{\n  \"") else None
out=re.sub(r'\[\s+("[^"\n]{1,110}"(?:,\s+"[^"\n]{1,110}")+)\s+\]',lambda m:"["+re.sub(r",\s+",", ",m[1])+"]",json.dumps(d,ensure_ascii=False,indent=indent))  # a model a line
open(site,"w").write(out+("\n" if raw.endswith("\n") else ""))
print(len(rows),"tested",ran,"open",len(good),"as Python",[(t,len(m)) for t,m in groups])
