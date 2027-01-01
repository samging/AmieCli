"""results.jsonl -> results.tsv (one line a model), errors.tsv (one line a fault: model, step, cause, message), errors.txt (the same by
cause, with every model it hit) and a count on the screen. Usage: report.py OUT_DIR"""
import json,re,sys,pathlib,collections
S=pathlib.Path(__file__).resolve().parent; O=pathlib.Path(sys.argv[1]); O.mkdir(parents=True,exist_ok=True)
rows=list({d["repo"]:d for f in("results.jsonl","redo.jsonl") if (S/f).exists() for d in map(json.loads,open(S/f))}.values())  # a rerun counts instead
clean=lambda t:re.sub(r"\s+"," ",re.sub(r"/private/tmp/\S*?/scratchpad/text/[wx]\d+/amp","AMP",str(t))).replace(str(S),"scratch").strip()
# (step, what the message holds, the cause in words, whose it is)
CAUSES=[("*","inner_attn/Sub","the export takes 16 tokens at most, in Python too","repo"),
 ("*","takes one text at a time","takes something other than text (audio, hashed letters)","repo"),
 ("OWNIDS","names the mask","ids of its own were given to a mask model without a mask","harness"),
 ("FAR","found week","writes the question a text answers, and was asked for an answer","harness"),
 ("FAR","","the answer far into a long text was not found","look"),("ABOUT","","about and one text answer differently","look"),
 ("REF-PAIR","","two texts scored differently from Python","look"),("REF-VEC","","the vector differs from Python's","look"),
 ("*","which is no vector of a text","a text generator the Hub lists as an embedding model","repo"),
 ("REF-ASK","Der Der","a text generator listed as fill-mask: the test asked it the wrong thing","harness"),
 ("LONG","ORT_FAIL|ORT_INVALID","long text not cut to the model's own limit, the run fails","vektor"),
 ("EMPTY","ORT_FAIL|ORT_INVALID","an empty text has no tokens and the graph's own error comes out","vektor"),
 ("REF-ASK","no mask token found","the test's mask word was wrong for this model (protein letters, <special1>)","harness"),
 ("*","that text can't fill|refused zeros in the shapes|answered nothing to","needs more than text (audio, labels to look for, line numbers)","repo"),
 ("OPEN","NaN or infinite on zeros","the opening check feeds zeros (padding) and refuses the model","vektor"),
 ("*","takes numbers separated by|vector inference needs exactly one|zero dimension at","takes something other than text (audio, hashed letters)","repo"),
 ("*","turning requests away|too many came","Hugging Face turned the request away","network"),
 ("*",r"guard: ","stopped by the run's guard","harness"),
 ("*","ships none|no tokenizer.json","no tokenizer.json in the repo","repo"),
 ("REF-ASK","one logit","one-number model (reranker) always answers 1.0","vektor"),
 ("REF-ASK","multi-label","multi-label model scored with softmax, not sigmoid","vektor"),
 ("REF-ASK","the span is","question answering gives token numbers, not the answer","vektor"),
 ("REF-ASK","no vector in the answer","embedding model answers its shape, not a vector","vektor"),
 ("REF-ASK",r"hidden state .* wanted","the file has no mask head, only hidden states","repo"),
 ("REF-ASK","read as labels","embedding model read as a tagger or classifier, answers labels that mean nothing","vektor"),
 ("REF-ASK",r"^ERR \d+ of \d+: \[['\"].*wanted '","masked word read at the wrong place","vektor"),
 ("REF-ASK","is no (tokens|mask|classify|answer) answer","the graph's output is of another kind than the Hub's label says","repo"),
 ("REF-ASK","","answer differs from a pipeline's","look"),
 ("REF-IDS","","token ids differ from Python's","look"),("REF-OUT","","numbers differ from Python's","look"),("REF-RUN","","the reference check itself failed","harness")]
def cause(k,v):
    for s,p,c,w in CAUSES:
        if s in("*",k) and re.search(p,v): return c,w
    m=re.sub(r"'[^']*'|\d+","_",v.removeprefix("ERR ")); return m[:110],"look"
tab=[];errs=[]
MB={r[2]:float(r[6]) for f in("run1.tsv","run2.tsv") for r in (l.rstrip("\n").split("\t") for l in open(S/f))}
for d in rows:
    if d.get("stage")=="size": continue
    said=d.get("said",{}); mine=[]
    if d.get("stage"): mine.append((d["stage"],clean(d.get("error",""))))
    mine+=[(k,clean(v)) for k,v in said.items() if v.startswith("ERR")]
    if any(k=="OPEN" for k,_ in mine): mine=[x for x in mine if x[0] in("OPEN","import")]
    F=[(k,v,*cause(k,v)) for k,v in mine]
    a=said.get("ASK","")
    if d["group"]=="embed" and a.startswith("OK") and not re.match("OK (hidden state|vector of)",a) and "REF-ASK" in said and not said.get("EMBED","").startswith("ERR"):
        F=[x for x in F if x[0]!="REF-ASK"]; v=clean(f"ERR a vector was wanted, read as labels: {a[3:200]}"); F.append(("REF-ASK",v,*cause("REF-ASK",v)))
    if said.get("EMBED","").startswith("ERR"): F=[x for x in F if x[0]!="REF-ASK"]  # no vector to compare: said once
    if said.get("ASK","").startswith("ERR"): F=[x for x in F if x[0] not in("ABOUT","FAR","OWNIDS")]  # it answers no text at all: said once
    ran=said.get("OPEN","").startswith("OK")
    core=[f for f in F if f[0] in("ASK","TOKENIZER","ENCODE","TENSORS","CLUSTER","REF-OUT","REF-IDS","test","info","import","OPEN","harness")]
    judged=[x for x in F if x[3]!="harness"]
    st="FAIL" if (not ran or core) else "WRONG" if any(f[0]=="REF-ASK" and f[3] not in("repo","harness") and "shape" not in f[2] for f in F) else "PART" if judged else "OK"
    cl=re.search(r"purity ([\d.]+) nearest ([\d.]+)",said.get("CLUSTER","")); ba=re.search(r"time (-?[\d.]+)",said.get("BATCH","")); sp=re.search(r"([\d.]+) ms",said.get("TENSORS",""))
    f=lambda k:("-" if k not in said else said[k].split(" ")[0].replace("NONE","-"))
    tab.append([d["repo"],d["group"],d.get("type",""),round(d.get("mb") or MB.get(d["repo"],0),1),st,F[0][0] if F else "",f("OPEN"),f("ASK"),f("REF-IDS"),f("REF-OUT"),f("REF-ASK"),cl[1] if cl else "-",cl[2] if cl else "-",ba[1] if ba else "-",f("THREADS"),f("EMPTY"),f("EMOJI"),f("LONG"),sp[1] if sp else "-",d.get("test",{}).get("peak_gb","-"),d.get("secs",""),"; ".join(dict.fromkeys(x[2] for x in F))])
    errs+=[(d["repo"],d["group"],st,k,c,w,v) for k,v,c,w in F]
H="repo group type MB status first_failed_step open ask ids_as_python numbers_as_python answer_as_python cluster_purity nearest_same_topic batch_cosine threads empty emoji long ms_a_text peak_gb seconds causes".split()
w=lambda n,h,r:(O/n).write_text("\t".join(h)+"\n"+"".join("\t".join(map(str,x))+"\n" for x in r))
w("results.tsv",H,sorted(tab,key=lambda r:({"FAIL":0,"WRONG":1,"PART":2,"OK":3}[r[4]],r[1],r[0].lower()))); w("errors.tsv",["repo","group","status","step","cause","whose","message"],sorted(errs,key=lambda e:(e[4],e[0].lower())))
by=collections.defaultdict(list)
for e in errs: by[(e[5],e[4])].append(e)
with open(O/"errors.txt","w") as f:
    for (who,c),es in sorted(by.items(),key=lambda x:(["vektor","look","repo","network","harness"].index(x[0][0]),-len(x[1]))):
        f.write(f"== {c}  [{who}, {len({e[0] for e in es})} models]\n"); [f.write(f"   {e[0]} | {e[3]} | {e[6]}\n") for e in es]; f.write("\n")
print(len(tab),"models",dict(collections.Counter(r[4] for r in tab)))
for g in("embed","classify","tokens","mask","answer"): print(" ",g,dict(collections.Counter(r[4] for r in tab if r[1]==g)))
for (who,c),es in sorted(by.items(),key=lambda x:-len(x[1])): print(f"{len({e[0] for e in es}):4} {who:8}{sorted({e[3] for e in es})} {c}   e.g. {es[0][0]}: {es[0][6][:170] if who=='look' else ''}")
