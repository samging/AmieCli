# 532 GGUF models, 2026-12-27 and 28 (macOS arm64, 16 GB)

Through `initModelOptimized`: `.gguf` -> `.pt2` -> `.pte`, asked two questions and more, then deleted. llama.cpp, in the test only, read the same
file and the same 9 texts (5 to 726 tokens); compared are the token ids and the next word's logits.

| Status | Models | |
|---|---|---|
| OK | 464 | converts, answers, and is as llama.cpp: its next word always among llama.cpp's best five, cosine 0.95 or more at the median |
| PART | 37 | converts and answers, and differs more than that, or couldn't be compared |
| FAIL | 31 | refused, with the reason said |

| Parameters | OK |
|---|---|
| up to 1.5B | 435 of 499 |
| 1.5B to 5B | 27 of 31 |
| 8B: Llama 3.1 8B, Qwen3 8B | 2 of 2 |

The two of 8B: converted in 6 min 40 s and 7 min 4 s, 4.9 and 5.0 GB, cosine 0.985 and 0.986, the next word the same on 7 of 9 texts.
Converting one took 43 GB of free disk. Before the fixes below 367 of 530 were OK. Models made again after a fix are listed with their last result.

## Found on the way, fixed

| Fault | |
|---|---|
| Qwen3 with heads of another width than its header's sizes give | 17 refused; 16 open, 14 of them OK |
| SmolLM2 1.7B wrote nonsense: one layer makes a value thousands of times the others, which 8-bit inputs lose. Such matrices stay in float, and a program that fails its check in 4 bits is made again in 8 | 0.858 -> 0.988 |
| Phi-4 mini: two sets of rotary factors, its tokenizer's cut, and an output head that 4 bits spoil (it stays in 8) | refused -> 0.999 |
| MiniCPM5: its tokenizer's cut and its merges | refused -> 0.97 |
| A model that reads a text from both sides opened as one that writes | refused, and why |
| Qwen 3.5, LFM2, Granite 4 and 4 H, Falcon H1, Mamba, Hunyuan, EXAONE 4, ERNIE 4.5, MiniCPM 4, OLMo, Pythia, BLOOM and mixtures of experts were refused | open; all but BLOOM have files that are OK |
| `rope.scaling` was refused or not read | applied |
| K2 Horizon was refused: Llama's layers, with a YaRN factor and a tokenizer's cut of its own | open; 2 of 3 OK. Its mixtures of experts are refused |
| T5 was refused: it reads with one half and writes with the other, so its program has two methods, compared with llama.cpp after four words of its own answer | open; 3 of 3 OK |
| A drafter (dflash, EAGLE) was refused as an unknown type | refused as what it is |
| A mixture of experts took a second a matrix to lower, 25 minutes for Granite 3 1B: its experts are three matrices a layer now | 360M in 1 min 14 s |

BLOOM's fault is its output head: with its input rounded to 8 bits the next word is another on some texts, unrounded it is right (1 GB instead of 250 MB).

`KazumaNaka/nazuna` is PART for its token ids: its vocabulary has pieces for bytes, which its original tokenizer and Vektor use and llama.cpp doesn't.

`perplexity-ai/PII-Tracer-GGUF` is one of those last: listed as PART, from before that fix.

## Refused

| | |
|---|---|
| A file that holds no whole language model: an adapter, or something else | 13 |
| An embedding model, which writes no text | 3 |
| A model type not supported: a dflash drafter | 1 |
| A tokenizer of a kind not known | 4 |
| Tensors that don't fit the model its header tells of | 4 |
| Weights packed in a private or very new way | 3 |
| Not downloaded: the file named isn't in the repo, or stopped (a 32B under the name of a 0.6B) | 3 |

`errors.txt` has the message of each.

## Where to look

`results.tsv`: one line a model (`convert_s` was timed with other conversions running, so it is long for the small ones). `runners/`:
`runner_g.py` (several at once), `runner_big.py` (one at a time, watching memory and disk), `lcside.py` and `pteside.py` (llama.cpp and the
program on the same texts), `report.py`.
