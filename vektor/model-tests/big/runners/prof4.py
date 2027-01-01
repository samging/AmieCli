"""Where an LLM export's memory goes: footprint sampled each second, the peak of each phase printed."""
import os, sys, subprocess, threading, time, re
sys.path.insert(0, "~/GitHubRepository/AmieConversion")
pid = os.getpid(); phase = ["start"]; peaks = {}; order = []; stop = False
def foot():
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint: ([\d.]+) (KB|MB|GB)", out)
    if not m: return 0
    v = float(m.group(1)); return v / 1024 if m.group(2) == "KB" else v * 1024 if m.group(2) == "GB" else v
def sample():
    while not stop:
        f = foot(); p = phase[0]
        if p not in peaks: order.append(p)
        peaks[p] = max(peaks.get(p, 0), f)
        if f > 6.0 * 1024: print(f"over 6 GB in {p}: stopping", flush=True); os._exit(3)
        time.sleep(0.5)
threading.Thread(target=sample, daemon=True).start()
def mark(p): phase[0] = p; print(f"{time.strftime('%H:%M:%S')} -> {p} (now {foot()/1024:.2f} GB)", flush=True)
from optimum.exporters.executorch.recipes import xnnpack
from optimum.exporters.executorch import integrations
import executorch.exir as exir
orig_lower = xnnpack.to_edge_transform_and_lower
def lower(*a, **k): mark("to_edge_transform_and_lower"); r = orig_lower(*a, **k); mark("to_executorch"); return r
xnnpack.to_edge_transform_and_lower = lower
from optimum.exporters.executorch.integrations import CausalLMExportableModule
orig_export = CausalLMExportableModule.export
def export(self, *a, **k): mark("torch.export"); r = orig_export(self, *a, **k); mark("after torch.export"); return r
CausalLMExportableModule.export = export
import gc, torch
def weight_bytes(model):
    seen = set(); total = 0; kinds = {}
    def add(t, name):
        nonlocal total
        if hasattr(t, "__tensor_flatten__") and type(t) is not torch.nn.Parameter and type(t) is not torch.Tensor:
            names, _ = t.__tensor_flatten__()
            for n in names: add(getattr(t, n), name)
            return
        st = t.untyped_storage(); key = st.data_ptr()
        if key in seen: return
        seen.add(key); b = st.nbytes(); total += b
        k = str(t.dtype); kinds[k] = kinds.get(k, 0) + b
    for n, p in list(model.named_parameters()) + list(model.named_buffers()):
        add(p.data if isinstance(p, torch.nn.Parameter) else p, n)
    return total, kinds
_orig_pe = CausalLMExportableModule._prepare_export_inputs
def prep(self):
    gc.collect()
    t, kinds = weight_bytes(self.model)
    print(f"weights held: {t/2**30:.2f} GB {{ {', '.join(f'{k}: {v/2**30:.2f}' for k, v in kinds.items())} }}, after gc {foot()/1024:.2f} GB", flush=True)
    i, c, d, strict = _orig_pe(self)
    return i, c, d, os.environ.get("STRICT", "1") == "1"
CausalLMExportableModule._prepare_export_inputs = prep
import torch.export as te
_n = [0]; _orig_te = te.export
def te_export(*a, **k):
    _n[0] += 1; n = _n[0]; mark(f"torch.export.export #{n}"); r = _orig_te(*a, **k); mark(f"after torch.export.export #{n}"); return r
te.export = te_export; torch.export.export = te_export
from torch.export import ExportedProgram
_orig_mod = ExportedProgram.module
def ep_module(self, *a, **k): mark("ep.module()"); r = _orig_mod(self, *a, **k); mark("after ep.module()"); return r
ExportedProgram.module = ep_module
from amieconv import llm
repo = sys.argv[1]
mark("download"); src = llm.download(repo)["path"]
mark("load + quantize (streamed)")
out = os.path.join(sys.argv[2], "model.pte")
r = llm._export(src, out, 1024, "8da4w", True, True)
mark("end export")
mark("end"); time.sleep(1.2); stop = True
for p in order: print(f"  {p:<32} peak {peaks[p]/1024:5.2f} GB")
print(r)
