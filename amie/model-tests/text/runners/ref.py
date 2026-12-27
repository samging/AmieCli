"""The dump of test.kts against Python: the same file, onnxruntime and tokenizers of its own. Prints @@REF lines."""
import json,sys,glob,re,pathlib,numpy as np,onnxruntime as ort
from tokenizers import Tokenizer
home,dump,kind=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]),sys.argv[3]
def say(k,v): print(f"@@\t{k}\t"+re.sub(r"\s+"," ",str(v))[:600],flush=True)
files=[f for f in home.rglob("*.onnx")]
o=ort.SessionOptions(); o.intra_op_num_threads=3; s=ort.InferenceSession(str(files[0]),o,providers=["CPUExecutionProvider"])
tj=next((f for f in (home/"tokenizer.json",files[0].parent/"tokenizer.json") if f.is_file()),None)
cfg=json.loads((home/"config.json").read_text()) if (home/"config.json").is_file() else {}
T={"tensor(int64)":np.int64,"tensor(int32)":np.int32,"tensor(float)":np.float32,"tensor(bool)":bool,"tensor(float16)":np.float16}
N=next((i.shape[1] for i in s.get_inputs() if i.name.startswith("input_ids") and len(i.shape)>1 and isinstance(i.shape[1],int)),0)
def run(ids,mask,types):
    f={}
    if N: ids,mask,types=[(a+[0]*N)[:N] if len(a)<=N else a[:N-1]+a[-1:] for a in (ids,mask,types)]
    for i in s.get_inputs():
        n=i.name.split(":")[0]; v={"input_ids":ids,"attention_mask":mask,"token_type_ids":types,"position_ids":list(range(len(ids)))}[n]
        f[i.name]=np.array([v]).astype(T.get(i.type,np.int64))
    return s.run(None,f)
names=[x.name for x in s.get_outputs()]
try:
    j=json.loads(tj.read_text()); j["padding"]=None; j["truncation"]=None; tok=Tokenizer.from_str(json.dumps(j))
except Exception as e: tok=None; say("REF-IDS",f"ERR {e}")
enc=lambda m:tok.encode(*m["pair"]) if "pair" in m else tok.encode(m["text"])
meta=json.loads((dump/"meta.json").read_text()) if (dump/"meta.json").exists() else []
if tok and meta:
    bad=[(m["text"][:40],m["ids"][:12],enc(m).ids[:12]) for m in meta if m["ids"]!=enc(m).ids]
    say("REF-IDS","OK the same ids" if not bad else f"ERR {len(bad)} of {len(meta)} texts give other ids: {bad[0]}")
low=1.0; worst=0.0; note=""
for m in meta:
    e=enc(m) if tok else None
    same=e and e.ids==m["ids"]; ids=m["ids"]; types=e.type_ids if same else [0]*len(ids)
    want=dict(zip(names,run(ids,[1]*len(ids),types)))
    for x in m["outs"]:
        a=np.fromfile(dump/x["file"],"<f4").astype(np.float64); w=np.asarray(want[x["name"]])
        if list(w.shape)!=x["shape"]: note=f"{x['name']} shape {x['shape']} wanted {list(w.shape)}"; low=-1; continue
        b=w.astype(np.float64).ravel()
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            note=f"{x['name']} has NaN or infinite values (python too: {not np.isfinite(b).all()})"; ok=np.isfinite(a)&np.isfinite(b); a,b=a[ok],b[ok]
        n=np.linalg.norm(a)*np.linalg.norm(b); low=min(low,1.0 if n==0 else float(a@b/n)); worst=max(worst,float(np.abs(a-b).max(initial=0)))
if meta: say("REF-OUT",("OK" if low>.999 else "ERR")+f" lowest cosine {low:.5f}, largest difference {worst:.4g} {note}")
# The vectors of answer(text, embed), against the repo's own pooling
vf=dump/"vectors.json"
if vf.exists() and meta:
    pc=home/"1_Pooling/config.json"; pc=json.loads(pc.read_text()) if pc.is_file() else {}; mj=home/"modules.json"; norm=not mj.is_file() or "Normalize" in mj.read_text()
    lowv=1.0; ln=0.0; how=""
    for v,m in zip(json.loads(vf.read_text()),meta):
        o={x["name"]:np.fromfile(dump/x["file"],"<f4").reshape(x["shape"]) for x in m["outs"]}
        flat=next((a[0] for n,a in o.items() if a.ndim==2 and "embed" in n),None)
        if flat is None:
            h=next((a[0] for a in o.values() if a.ndim==3),None)
            if h is None: how="no hidden states"; break
            on=lambda k,w:pc.get("pooling_mode_"+k) or pc.get("pooling_mode")==w
            p=[f() for k,w,f in (("cls_token","cls",lambda:h[0]),("max_tokens","max",lambda:h.max(0)),("lasttoken","lasttoken",lambda:h[-1])) if on(k,w)]
            if not p or pc.get("pooling_mode_mean_tokens"): p.append(h.mean(0))
            flat=np.concatenate(p); how="cls" if on("cls_token","cls") else "last" if on("lasttoken","lasttoken") else "mean"
        if norm: flat=flat/np.linalg.norm(flat)
        v=np.array(v); lowv=min(lowv,float(v@flat/np.linalg.norm(v)/np.linalg.norm(flat))) if v.shape==flat.shape else -1; ln=max(ln,abs(float(np.linalg.norm(v)/np.linalg.norm(flat))-1))
    say("REF-VEC",("OK" if lowv>.9999 and ln<1e-3 else "ERR")+f" lowest cosine {lowv:.6f}, length off by {ln:.2g}, pooled by {how or 'the model'}, normalized {norm}")
# What a pipeline would answer, against what inference() said
af=dump/"asked.json"; lab={int(k):v for k,v in (cfg.get("id2label") or {}).items()}
if af.exists() and meta:
    asked=json.loads(af.read_text()); wrong=[]; 
    for a,m in zip(asked,meta):
        x=m["outs"][0]; v=np.fromfile(dump/x["file"],"<f4").reshape(x["shape"]).astype(np.float64)
        if kind=="classify" and v.ndim==2:
            z=v[0]; one=len(z)==1 or cfg.get("problem_type")=="multi_label_classification"
            already=(z>=0).all() and (z<=1).all() and abs(z.sum()-1)<.01 and len(z)>1
            p=z if already else 1/(1+np.exp(-z)) if one else np.exp(z-z.max())/np.exp(z-z.max()).sum()
            got={l.rsplit(":",1)[0]:float(l.rsplit(":",1)[1]) for l in a if ":" in l}
            exp={lab.get(i,str(i)):float(q) for i,q in enumerate(p)}
            if set(got)!=set(exp): wrong.append(f"labels {list(got)[:3]} wanted {list(exp)[:3]}")
            elif max(abs(got[k]-exp[k]) for k in exp)>.02: k=max(exp,key=lambda k:abs(got[k]-exp[k])); wrong.append(f"{k} {got[k]:.3f} wanted {exp[k]:.3f}"+(" (sigmoid: "+("one logit" if len(z)==1 else "multi-label")+")" if one else ""))
        elif kind=="tokens" and v.ndim==3:
            exp=[lab.get(int(i),str(int(i))) for i in v[0].argmax(-1)][:len(m["ids"])]; got=[l.rsplit(":",1)[-1] for l in a]
            if got!=exp and [g[-6:] for g in got]!=[e[-6:] for e in exp]: wrong.append(f"{a[:4]} wanted {exp[:4]}")
        elif kind=="mask" and v.ndim==3 and tok:
            mt=re.search(r"(\[MASK\]|<mask>|<\|mask\|>|<special1>)",m["text"]); mid=tok.token_to_id(mt[1]) if mt else None
            if mid in m["ids"]:
                w=tok.decode([int(v[0][m["ids"].index(mid)].argmax())]).strip()
                if not a or w.lower() not in a[0].lower(): wrong.append(f"{a[:2]} wanted '{w}'")
            else: wrong.append(f"no mask token found in '{m['text'][:40]}'")
        elif kind=="answer" and len(m["outs"])>1:
            # As the question-answering pipeline: the text's own tokens and the first of all, a softmax over them, the best start x end
            by={o["name"]:np.fromfile(dump/o["file"],"<f4").astype(np.float64) for o in m["outs"]}; ks=list(by)
            st=by[next((k for k in ks if "start" in k),ks[0])]; en=by[next((k for k in ks if "end" in k),ks[1])]; e=enc(m); text=m["pair"][1]
            on=[i for i,q in enumerate(e.sequence_ids) if q==1 and i<len(st)]; keep=[0]+on
            sm=lambda v:(lambda z:np.exp(z-z.max())/np.exp(z-z.max()).sum())(v[keep]); ps,pe=dict(zip(keep,sm(st))),dict(zip(keep,sm(en)))
            p,i,j=max((ps[i]*pe[j],i,j) for i in on for j in on if i<=j<i+30)
            inner=text[e.offsets[i][0]:e.offsets[j][1]].strip(); c0,c1=e.token_to_word(i),e.token_to_word(j)
            outer=text[e.word_to_chars(c0,1)[0]:e.word_to_chars(c1,1)[1]].strip() if c0 is not None and c1 is not None else inner
            got,score=(a[0].rsplit(":",1)+["nan"])[:2] if a else ("","nan")
            if inner not in got or got not in outer or abs(float(score)-p)>.01: wrong.append(f"answered {a[:2]}, a pipeline '{inner[:60]}' (its words '{outer[:60]}') {p:.4f}")
        elif kind=="embed": wrong.append(f"{a[:2]}: no vector") if not a or not a[0].startswith("vector of") else None
        else: wrong.append(f"output {x['name']} {x['shape']} is no {kind} answer: {a[:2]}")
    say("REF-ASK","OK as a pipeline answers" if not wrong else f"ERR {len(wrong)} of {len(meta[:len(asked)])}: {wrong[0]}")
# Two texts scored together, a reranker's query and passage
pf=dump/"pairs.json"
if pf.exists() and tok:
    off=[]
    for q,t,said in json.loads(pf.read_text()):
        e=tok.encode(q,t); z=np.asarray(run(e.ids,[1]*len(e.ids),e.type_ids)[0]).astype(np.float64).ravel(); one=len(z)==1 or cfg.get("problem_type")=="multi_label_classification"
        already=(z>=0).all() and (z<=1).all() and (len(z)==1 or abs(z.sum()-1)<.01); p=z if already and "logit" not in names[0] else 1/(1+np.exp(-z)) if one else np.exp(z-z.max())/np.exp(z-z.max()).sum()
        k=int(p.argmax()); label,score=said.rsplit(":",1)
        if label!=lab.get(k,str(k)) or abs(float(score)-p[k])>.01: off.append(f"{said} wanted {lab.get(k,k)}:{p[k]:.4f}")
    say("REF-PAIR","OK as Python scores the pairs" if not off else f"ERR {len(off)} of 2: {off[0]}")
