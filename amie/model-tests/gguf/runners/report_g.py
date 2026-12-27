"""results_g.jsonl -> OUT/results.tsv (a line a model) and OUT/errors.txt. Usage: report_g.py OUT_DIR"""
import json,re,sys,pathlib,collections
S=pathlib.Path(__file__).resolve().parent; O=pathlib.Path(sys.argv[1]); O.mkdir(parents=True,exist_ok=True)
rows=list({d["repo"]:d for f in ("results_g.jsonl","results_g2.jsonl","results_g3.jsonl","results_g4.jsonl","results_g5.jsonl","results_g6.jsonl","results_g8.jsonl") if (S/f).exists() for d in map(json.loads,open(S/f))}.values())  # the last run of a model counts
clean=lambda t:re.sub(r"\s+"," ",re.sub(r"/private/tmp/\S*?/amp(?=/)","AMP",str(t))).replace(str(S),"scratch").strip()
tab=[];errs=[]
for d in sorted(rows,key=lambda d:(d["arch"],d["params"],d["repo"])):
    s=d.get("said",{}); lc=s.get("LC-OUT",""); m=re.search(r"lowest ([\d.-]+) median ([\d.-]+); next token the same (\d+/\d+)",lc); sec=re.search(r"converted in ([\d.]+) s",d.get("converted","")); own=re.search(r"cosine ([\d.]+)",d.get("converted",""))
    bad=[(k,clean(v)) for k,v in s.items() if v.startswith("ERR")]
    five=re.search(r"best five (\d+)/(\d+)",lc)
    if m and five and five[1]==five[2] and float(m[2])>=.95: bad=[b for b in bad if b[0]!="LC-OUT"]
    if d.get("stage"): bad.insert(0,(d["stage"],clean(d.get("error",""))))
    opens=s.get("OPEN","").startswith("OK")
    st="FAIL" if not opens else "OK" if not bad else "PART"
    ask=re.match(r"OK (\d+) ms: (.*)",s.get("ASK1","")); tests=[x.get("peak_gb",0) for k,x in d.items() if k=="test"]
    tab.append([d["repo"],d["arch"],round(d["params"]/1e6),d.get("file",""),d.get("mb",""),st,round(float(sec[1])) if sec else "-",(tests or ["-"])[0],own[1] if own else "-",s.get("LC-IDS","-").split(" ")[0],m[2] if m else "-",m[1] if m else "-",m[3] if m else "-",(ask[2] if ask else "-")[:120],"warned" if d.get("warning") else "", bad[0][1][:300] if bad else ""])
    errs+=[(d["repo"],k,v[:700]) for k,v in bad]
H="repo architecture Mparameters file MB status convert_s peak_gb cosine_own llamacpp_ids llamacpp_cosine_median llamacpp_cosine_lowest next_token_same capital_of_France warning why".split()
(O/"results.tsv").write_text("\n".join("\t".join(map(str,r)) for r in [H]+tab)+"\n")
(O/"errors.txt").write_text("\n".join(f"{r}\n  {k}: {v}" for r,k,v in errs)+"\n")
(O/"ms.json").write_text(json.dumps({d["repo"]:re.match(r"OK (\d+ ms)",d.get("said",{}).get("ASK2",""))[1] for d in rows if d.get("said",{}).get("ASK2","").startswith("OK")}))
print(len(tab),collections.Counter(r[5] for r in tab))
for r in tab: print("  ".join(str(x)[:44] for x in (r[0],r[1],r[2],r[5],r[6],r[7],r[8],*r[9:13],r[13],r[15][:160])))
