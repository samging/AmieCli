"""Where the fake-traced export's memory goes (amieconv.llm, fake=True), in this one process: footprint sampled every
half second, the peak of each phase printed; stops at 6 GB. Usage: prof5.py <repo> <work folder> [fake|real]"""
import os, re, sys, subprocess, threading, time
sys.path.insert(0, os.path.expanduser("~/GitHubRepository/AmieConversion"))
pid = os.getpid(); phase = ["start"]; peaks = {}; order = []; stop = [False]
def foot():
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint: ([\d.]+) (KB|MB|GB|B)\b", out)
    if not m: return 0.0
    return float(m.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024, "B": 1 / 2**20}[m.group(2)]
def sample():
    while not stop[0]:
        try: f = foot()
        except Exception: f = 0.0
        p = phase[0]
        if p not in peaks: order.append(p)
        peaks[p] = max(peaks.get(p, 0), f)
        if f > 6.0 * 1024:
            print(f"over 6 GB in {p}: stopping", flush=True)
            for q in order: print(f"  {q:<34} peak {peaks[q]/1024:5.2f} GB", flush=True)
            os._exit(3)
        time.sleep(0.5)
threading.Thread(target=sample, daemon=True).start()
def mark(p): phase[0] = p; print(f"{time.strftime('%H:%M:%S')} -> {p} (now {foot()/1024:.2f} GB)", flush=True)

import torch, torch.export as te
from torch.export import ExportedProgram
from optimum.exporters.executorch.recipes import xnnpack
from amieconv import llm
_n = [0]; _te = te.export
def te_export(*a, **k):
    _n[0] += 1; n = _n[0]; mark(f"torch.export #{n}"); r = _te(*a, **k); mark(f"after torch.export #{n}"); return r
te.export = te_export; torch.export.export = te_export
_mod = ExportedProgram.module
def ep_module(self, *a, **k): mark("ep.module()"); r = _mod(self, *a, **k); mark("after ep.module()"); return r
ExportedProgram.module = ep_module
_mat = llm._Fake.materialize
def materialize(self, program):
    mark("materialize"); r = _mat(self, program); mark(f"after materialize ({r} tensors)")
    import collections, torch
    seen, kinds = set(), collections.Counter()
    for store in (program.state_dict, program.constants):
        for k, v in store.items():
            if isinstance(v, torch.Tensor):
                st = v.untyped_storage()
                if st.data_ptr() in seen: continue
                seen.add(st.data_ptr()); kinds[f"{v.dtype} {k.rsplit('.', 1)[-1]}"] += st.nbytes()
    print("  real weights held:", f"{sum(kinds.values()) / 2**30:.2f} GB", {k: f"{b / 2**30:.3f}" for k, b in kinds.most_common(8)}, flush=True)
    return r
llm._Fake.materialize = materialize
_lower = xnnpack.to_edge_transform_and_lower
def lower(*a, **k): mark("to_edge_transform_and_lower"); r = _lower(*a, **k); mark("to_executorch and save"); return r
xnnpack.to_edge_transform_and_lower = lower

repo, work = sys.argv[1], sys.argv[2]
kind = sys.argv[3] if len(sys.argv) > 3 else "fake"
mark("download"); src = llm.download(repo)["path"]
mark("load")
r = llm._export(src, os.path.join(work, kind, "model.pte"), 1024, "8da4w", True, True, fake=(kind == "fake"))
mark("end"); time.sleep(1.2); stop[0] = True
for q in order: print(f"  {q:<34} peak {peaks[q]/1024:5.2f} GB")
print(r)
