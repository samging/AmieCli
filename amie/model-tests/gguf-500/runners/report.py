import sys,re,json,collections; sys.path.insert(0,sys.argv[2]); from final import R,verdict
from pathlib import Path; out=Path(sys.argv[1]); clean=lambda s: re.sub(r"\s+"," ",str(s or "")).replace(str(Path.home()),"~").replace("|","/").strip()
V={r:verdict(d) for r,d in R.items()}; c=collections.Counter(V.values()); rows=[]; errs=[]; why=collections.Counter(); ex={}
def reason(d):
    s=clean(d.get("said",{}).get("OPEN") or d.get("import",{}).get("why") or d.get("import",{}).get("error") or d.get("stage")); return s
def kind(d,s):
    for p,k in ((r"cuts words the way of|tokenizer is of the kind","a tokenizer of a kind not known"),(r"header doesn't say","a file that holds no whole language model: an adapter, or something else"),(r"both sides|an embedding model","an embedding or labelling model, which writes no text"),
                (r"_exps","a mixture of experts under the name of a plain Llama or Qwen"),(r"of the architecture|MambaConfig|model has not","a model type not supported"),
                (r"valid GGMLQuantizationType|scale2","weights packed in a private or very new way"),(r"^import$","not downloaded: the file named isn't in the repo"),(r"no place in|config is not all","a header that doesn't say all of its model, or tensors it doesn't tell of")):
        if re.search(p,s,re.I): return k
    return "other"
for r,d in sorted(R.items(),key=lambda x:(x[1].get("arch",""),float(x[1].get("params") or 0))):
    s=d.get("said",{}); x=s.get("LC-OUT",""); g=lambda p: (re.search(p,x) or [None,"-"])[1]; own=(re.search(r"cosine ([\d.]+)",d.get("converted","")) or [None,"-"])[1]; sec=(re.search(r"converted in ([\d.]+)",d.get("converted","")) or [None,"-"])[1]
    fail=reason(d) if V[r]=="FAIL" else ""
    rows.append([r,d.get("arch"),round(float(d.get("params") or 0)/1e6),d.get("file","-"),round(float(d.get("mb") or 0)) or "-",V[r],sec,d.get("test",{}).get("peak_gb","-"),own,"OK" if s.get("LC-IDS","").startswith("OK") else "-" if not s.get("LC-IDS") else "differ",g(r"median ([\d.]+)"),g(r"lowest ([\d.]+)"),g(r"same (\d+/\d+)"),clean(s.get("ASK1"))[:90] or "-",clean(d.get("warning"))[:160],fail[:200]])
    if fail: errs.append(f"{r}\n  {fail[:600]}"); k=kind(d,fail); why[k]+=1; ex.setdefault(k,[]).append(r)
H="repo architecture Mparameters file MB status convert_s peak_gb cosine_own llamacpp_ids llamacpp_cosine_median llamacpp_cosine_lowest next_token_same capital_of_France warning why".split()
(out/"results.tsv").write_text("\n".join("\t".join(map(str,x)) for x in [H]+rows)+"\n"); (out/"errors.txt").write_text("\n".join(errs)+"\n")
print(len(R),dict(c)); print(why.most_common()); print({k:v[:4] for k,v in ex.items() if k in("other","stopped by the test's limits")})
b=collections.Counter(); ok=collections.Counter()
for r,d in R.items():
    p=float(d.get("params") or 0)/1e9; k="up to 1.5B" if p<=1.5 else "1.5B to 5B" if p<=5.2 else "8B"; b[k]+=1; ok[k]+=V[r]=="OK"
print({k:(ok[k],b[k]) for k in b}); a=collections.Counter(d.get("arch") for r,d in R.items() if V[r]=="FAIL"); print(a.most_common(40)); print([x[0] for x in rows if x[5]=="PART"])
