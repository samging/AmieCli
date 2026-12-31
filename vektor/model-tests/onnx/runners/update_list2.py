"""Writes all ONNX test results (the first 100, their reruns, the next 100) into vektor/ONNX_MODELS.txt: a TESTED
section with the causes of the failures, and the checklist's boxes ticked. A later run of a repo replaces an earlier one."""
import re
from collections import Counter
S = "scratch"
P = "~/GitHubRepository/AmieCli/vektor/ONNX_MODELS.txt"
def read(f):
    try: return [l.rstrip("\n").split("\t") for l in open(f) if l.strip()]
    except FileNotFoundError: return []
res, order = {}, []
for f in ["onnx100", "rerun", "rerun2", "onnx200", "rerun3", "rerun4", "rerun5", "rerun6"]:
    for r in read(f"{S}/{f}/results.tsv"):
        if r[0] not in res: order.append(r[0])
        res[r[0]] = r
rows = [res[k] for k in order]
planned = len({l.split("\t")[2] for f in ["onnx100", "onnx200"] for l in open(f"{S}/{f}/models.tsv") if l.strip()})

CAUSES = [  # (what the failure says, why, in a few words)
    (r"a tokenizer.json: its repo", "the repo ships no tokenizer.json (the message says whose to put there)"),
    (r"untagged enum|out of vocabulary", "its tokenizer.json is one the tokenizers library can't read"),
    (r"past_key_values|position_ids' that text can't fill|refused zeros in the shapes it declares \(input_ids", "a decoder with a KV cache: initModel has no generation loop for raw exports (use a GenAI build)"),
    (r"has an input '(task_id|image_features)'", "an input text can't fill (a task id, image or audio features): tensor API only"),
    (r"one session, not an encoder and decoder pair", "one session asked as a pair by the test: opens for the tensor API"),
    (r"float16", "a GenAI build in float16: the chat feeds float32"),
    (r"Invalid rank|invalid dimensions|missing pixel_values", "a speech or OCR pair whose encoder input the probe shapes wrong"),
    (r"refused zeros|NaN or infinite", "the model refused a zero tensor in its declared shapes (dynamic sizes the probe can't guess)"),
    (r"Kernel not found|Failed to find kernel", "an operator ONNX Runtime's CPU provider lacks"),
    (r"RAM reached|free disk", "stopped by the RAM or disk guard"),
    (r"nothing import takes", "import found no file it takes"),
    (r"import takes \d+ MB, over", "not run: the import is over 2 GB"),
]
def cause(r):
    what = r[9] if len(r) > 9 else ""
    for pat, why in CAUSES:
        if re.search(pat, what): return why
    return "other: " + what[:80]

s = open(P).read()
s = s.split("\nTESTED ")[0].rstrip("\n") + "\n"
def tick(m):
    r = res.get(m.group(2))
    if not r: return m.group(0)
    return f"[{ {'OK': 'x', 'FAIL': '!', 'SKIP': '-'}[r[6]] }] {m.group(2)}"
s = re.sub(r"\[(.)\] (\S+)", tick, s)
names = {"text": "text encoders", "pair": "encoder and decoder pairs", "tensor": "tensor-only", "genai": "GenAI builds",
         "decoder": "decoder-only exports", "speech": "speech"}
by = Counter((r[1], r[6]) for r in rows)
ok = sum(r[6] == "OK" for r in rows); fail = sum(r[6] == "FAIL" for r in rows); skip = len(rows) - ok - fail
L = ["", f"TESTED {len(rows)} of {planned}, on this Mac: imported into a scratch AMP, opened with initModel (its check),",
     "asked one thing of its kind, then deleted. Imports over 2 GB not run; RAM and free disk guarded (6 GB, 3 GB).",
     "A repo that failed on a bug fixed since was run again; its last run is the one shown. Logs: model-tests/", "",
     f"  passed {ok}, failed {fail}, not run {skip}"]
for g in names:
    n = sum(v for (gg, _), v in by.items() if gg == g)
    if n: L.append(f"  {names[g]:<28} {by[(g,'OK')]:>3} of {n:<3} passed" + (f", {by[(g,'SKIP')]} not run (over 2 GB)" if by[(g,'SKIP')] else ""))
L += ["", "  why the others did not pass:"]
for why, n in Counter(cause(r) for r in rows if r[6] != "OK").most_common():
    L.append(f"  {n:>4}  {why}")
L.append("")
for r in rows:
    repo, g, task, mt, mb, peak, res_, stage, secs = r[:9]; what = r[9] if len(r) > 9 else ""
    box = {"OK": "x", "FAIL": "!", "SKIP": "-"}[res_]
    what = re.sub(r"\(looked in [^)]*\)", "", what.split(" | passed its check")[0])
    L.append(f"  [{box}] {repo:<58} {task:<29} {mb:>5} MB  {peak:>4} GB  " + (f"{stage}: " if res_ != "OK" else "") + what[:110])
open(P, "w").write(s + "\n".join(L) + "\n")
print(f"{len(rows)} results written: {ok} OK, {fail} FAIL, {skip} SKIP")
