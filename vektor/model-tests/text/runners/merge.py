"""Puts a rerun into a run's files: each model of the rerun replaces its lines, and `run` says which run a line is from.
Usage: merge.py FIRST_DIR RERUN_DIR OUT_DIR, each with the results.tsv and errors.tsv that report.py writes"""
import sys,pathlib,collections
first,again,out=map(pathlib.Path,sys.argv[1:4])
def read(p):
    h,*r=[l.rstrip("\n").split("\t") for l in open(p)]; return h,r
order={"FAIL":0,"WRONG":1,"PART":2,"OK":3}
redone={r[0] for r in read(again/"results.tsv")[1]}
for name in("results.tsv","errors.tsv"):
    (h,a),(_,b)=read(first/name),read(again/name)
    if h[-1]=="run": a=[r for r in a]
    else: h=h+["run"]; a=[r+["1"] for r in a]
    rows=[r for r in a if r[0] not in redone]+[r+["2"] for r in b]
    rows.sort(key=(lambda r:(order[r[4]],r[1],r[0].lower())) if name=="results.tsv" else (lambda r:(r[4],r[0].lower())))
    (out/name).write_text("\n".join("\t".join(r) for r in [h]+rows)+"\n")
    if name=="results.tsv": print(len(rows),dict(collections.Counter(r[4] for r in rows)))
    else:
        by=collections.defaultdict(list)
        for r in rows: by[(r[5],r[4])].append(r)
        with open(out/"errors.txt","w") as f:
            for (who,c),es in sorted(by.items(),key=lambda x:(["vektor","look","repo","network","harness"].index(x[0][0]),-len(x[1]))):
                f.write(f"== {c}  [{who}, {len({e[0] for e in es})} models]\n"); [f.write(f"   {e[0]} | {e[3]} | {e[6]}\n") for e in es]; f.write("\n"); print(len({e[0] for e in es}),who,c)
