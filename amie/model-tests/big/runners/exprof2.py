import sys, os
sys.path.insert(0, "~/GitHubRepository/AmieConversion")
import torch, torch.export as te
from torch.profiler import profile, ProfilerActivity
from amieconv import llm
_orig = te.export; n = [0]
def wrapped(*a, **k):
    n[0] += 1
    if n[0] != 1: return _orig(*a, **k)
    import traceback, collections
    seen = collections.Counter(); orig_clone = torch.Tensor.clone
    from torch.overrides import TorchFunctionMode
    class M(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.clone and args and not getattr(args[0], "fake_mode", None) and type(args[0]).__name__ in ("Tensor", "Parameter") and args[0].numel() > 100000:
                st = traceback.extract_stack()[-9:-1]
                seen["\n".join(f"{f.filename.split('site-packages/')[-1]}:{f.lineno} {f.name}" for f in st)] += 1
            return func(*args, **(kwargs or {}))
    import torch._dynamo.utils as du
    orig_ci = du.clone_input
    def ci(x, *a, **k):
        st = traceback.extract_stack()[-8:-1]
        seen["clone_input\n" + "\n".join(f"{f.filename.split('site-packages/')[-1]}:{f.lineno} {f.name}" for f in st)] += 1
        return orig_ci(x, *a, **k)
    du.clone_input = ci
    r = _orig(*a, **k)
    for s_, c in seen.most_common(4): print(c, "x\n" + s_ + "\n", flush=True)
    os._exit(0)
te.export = wrapped; torch.export.export = wrapped
src = llm.download(sys.argv[1])["path"]
llm._export(src, sys.argv[2] + "/m.pte", 1024, "8da4w", True, True)
