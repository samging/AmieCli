"""One line a model, its latest result, by the published rule"""
import json,collections,re
R={}
for w in "abcdfghejkmnpqr":
    try:
        for l in open(f"results_{w}.jsonl"):
            d=json.loads(l); d["w"]=w
            if d["repo"] in R and not d.get("said",{}).get("OPEN") and R[d["repo"]].get("said",{}).get("OPEN","").startswith("OK"): continue
            R[d["repo"]]=d
    except FileNotFoundError: pass
def verdict(d):
    s=d.get("said",{}); o=s.get("OPEN",""); x=s.get("LC-OUT","")
    if not o.startswith("OK"): return "FAIL"
    if "cosine" not in x: return "PART"
    med=float(x.split("median ")[1].split(";")[0]); a,b=x.split("best five ")[1].split("/"); 
    return "OK" if med>=.95 and a==b.strip()[:len(a)] and s.get("LC-IDS","").startswith("OK") else "PART"
if __name__=="__main__":
    c=collections.Counter(verdict(d) for d in R.values()); print(len(R),dict(c))
    for r,d in R.items():
        if verdict(d)=="PART": s=d["said"]; print("PART",r,s.get("LC-IDS","")[:40],"|",re.sub(r"\s+"," ",s.get("LC-OUT",""))[:125])
