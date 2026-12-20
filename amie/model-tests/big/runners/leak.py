import sys, gc, os, re, subprocess
sys.path.insert(0, "~/GitHubRepository/AmieConversion")
import torch
from amieconv import llm
from transformers import AutoConfig
def foot():
    out = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    m = re.search(r"Footprint: ([\d.]+) (KB|MB|GB)", out); v = float(m.group(1))
    return v / 1024 / 1024 if m.group(2) == "KB" else v / 1024 if m.group(2) == "MB" else v
src = llm.download(sys.argv[1])["path"]
print(f"start {foot():.2f} GB", flush=True)
model = llm._streamed_loader("8da4w", "8w").from_pretrained(src, config=AutoConfig.from_pretrained(src))
gc.collect()
print(f"loaded {foot():.2f} GB", flush=True)
big = [o for o in gc.get_objects() if isinstance(o, torch.Tensor) and not o.is_meta and type(o) in (torch.Tensor, torch.nn.Parameter) and o.dtype == torch.float32 and o.numel() > 10_000_000]
for t in big:
    refs = [type(r).__name__ for r in gc.get_referrers(t) if r is not big]
    print(" fp32 alive", tuple(t.shape), type(t).__name__, refs[:6])
print("big fp32 tensors:", len(big))
del model; gc.collect(); print(f"model deleted {foot():.2f} GB", flush=True)
