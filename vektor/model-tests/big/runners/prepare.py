"""A text model folder (AMP/models/text/<name>) for a Hugging Face LLM: its tokenizer and chat template, and a
genai_config.json with what TextModel reads (family, end tokens). Prints the parameter count."""
import json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, model_info

repo, folder = sys.argv[1], Path(sys.argv[2])
folder.mkdir(parents=True, exist_ok=True)
info = model_info(repo, expand=["safetensors"])
params = (info.safetensors.total if info.safetensors else 0) or 0
# Not started when its weights, the program (about half of them) and 1 GB of room don't fit on the disk
import shutil
weights = sum((f.size or 0) for f in model_info(repo, files_metadata=True).siblings if f.rfilename.endswith(".safetensors"))
need, free = weights * 1.5 + 2**30, shutil.disk_usage(Path.home()).free
if need > free:
    print("NOSPACE", params, "not tested: needs %.1f GB free (weights %.1f GB), %.1f GB free" % (need / 2**30, weights / 2**30, free / 2**30))
    sys.exit(0)
got = {}
for f in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
    try:
        got[f] = json.loads(Path(hf_hub_download(repo, f, local_dir=folder)).read_text()) if f.endswith(".json") else True
    except Exception as e:
        if type(e).__name__ == "GatedRepoError":
            print("GATED", params, "a gated repo whose licence this account has not accepted on the Hub (403)"); sys.exit(0)
if "tokenizer.json" not in got:
    print("NOTOKENIZER", params); sys.exit(0)
cfg, gen = got.get("config.json", {}), got.get("generation_config.json", {})
eos = gen.get("eos_token_id", cfg.get("eos_token_id"))
eos = eos if isinstance(eos, list) else [eos] if eos is not None else []
(folder / "genai_config.json").write_text(json.dumps({"model": {"type": cfg.get("model_type", ""), "eos_token_id": eos,
    "decoder": {"filename": "model.onnx"}}}))
print("OK", params)
