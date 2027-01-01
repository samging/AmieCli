"""The same model exported twice, traced with its real weights and traced fake (amieconv.llm, fake=True): the
programs compared byte for byte, each export's time and peak footprint (macOS `footprint`, its process tree)."""
import os, re, sys, time, json, hashlib, subprocess, threading
sys.path.insert(0, os.path.expanduser("~/GitHubRepository/AmieConversion"))
from amieconv import llm

def tree(pid):
    out = [pid]
    for c in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split():
        out += tree(int(c))
    return out

def foot(pids):
    args = sum((["-p", str(p)] for p in pids), [])
    o = subprocess.run(["footprint", *args], capture_output=True, text=True).stdout
    tot = 0.0
    for m in re.finditer(r"Footprint: ([\d.]+) (KB|MB|GB|B)\b", o):
        tot += float(m.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024, "B": 1 / 2**20}[m.group(2)]
    return tot

def run(kind, src, out):
    peak = [0.0]; stop = [False]
    def watch():
        while not stop[0]:
            try:
                f = foot(tree(os.getpid()))
            except Exception as e:
                print(f"watch: {e}", flush=True); f = 0.0
            peak[0] = max(peak[0], f)
            if f > 6 * 1024: print(f"{kind}: over 6 GB, stopping", flush=True); os.killpg(0, 9)
            time.sleep(0.5)
    threading.Thread(target=watch, daemon=True).start()
    t = time.time()
    try:
        r = llm.export(src, out, 1024, "8da4w", True, True, fake=(kind == "fake"))
    except Exception as e:
        r = {"failed": str(e)[-3000:]}
    stop[0] = True
    r["peak_gb"] = round(peak[0] / 1024, 2); r["wall"] = round(time.time() - t, 1)
    return r

def digest(path):
    h = hashlib.sha256(); h.update(open(path, "rb").read()); return h.hexdigest()[:16]

os.setpgrp()
repo, work = sys.argv[1], sys.argv[2]
src = llm.download(repo)["path"]
res = {}
for kind in sys.argv[3:] or ["real", "fake"]:
    out = os.path.join(work, kind, "model.pte")
    r = run(kind, src, out); res[kind] = r
    if "pte" in r:
        r["files"] = {os.path.basename(f): [os.path.getsize(f), digest(f)] for f in [r["pte"]] + r["ptd"]}
    print(kind, json.dumps(r)[:3500], flush=True)
if all("files" in res.get(k, {}) for k in ("real", "fake")):
    print("SAME PROGRAM" if res["real"]["files"] == res["fake"]["files"] else "DIFFERENT PROGRAMS", flush=True)
