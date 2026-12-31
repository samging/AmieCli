import sys, os
sys.path.insert(0, "~/GitHubRepository/AmieConversion")
import torch, torch.export as te
from torch.profiler import profile, ProfilerActivity
from amieconv import llm
_orig = te.export; n = [0]
def wrapped(*a, **k):
    n[0] += 1
    if n[0] != 1: return _orig(*a, **k)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, with_stack=False) as p:
        r = _orig(*a, **k)
    print(p.key_averages().table(sort_by="self_cpu_memory_usage", row_limit=15), flush=True)
    os._exit(0)
te.export = wrapped; torch.export.export = wrapped
src = llm.download(sys.argv[1])["path"]
llm._export(src, sys.argv[2] + "/m.pte", 1024, "8da4w", True, True)
