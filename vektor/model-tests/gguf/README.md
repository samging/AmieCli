# GGUF models, 2026-12-27 (macOS arm64, 16 GB)

54 GGUF repos through `initModelOptimized`: `.gguf` -> `.pt2` -> `.pte`, asked two questions, then deleted. llama.cpp read the same file and
the same 9 texts (5 to 726 tokens); compared are the token ids and the next word's logits. A run was stopped at 6 GB of RAM.

| Status | Models | |
|---|---|---|
| OK | 38 | converts, answers, and is as llama.cpp: its next word always among llama.cpp's best five, cosine 0.95 or more at the median |
| PART | 4 | converts and answers, with a difference explained below |
| FAIL | 12 | refused, with the reason said |

Gemma: 15 of 17. Gemma's own licence applies to every build of it.

| Repo | Architecture | Parameters | Cosine, median | Next word the same |
|---|---|---|---|---|
| `ggml-org-dev/tinygemma3-GGUF` | gemma3 | 38M | 0.9992 | 9/9 |
| `DevQuasar/google.gemma-3-270m-GGUF` | gemma3 | 268M | 0.9983 | 9/9 |
| `mwashington4/wren-270m-ok-cpt` | gemma3 | 268M | 0.9883 | 8/9 |
| `osazain/ryde-copilot-270m-v2-gguf` | gemma3 | 268M | 0.9965 | 8/9 |
| `pvlj/functiongamma-270m-intent-extractor` | gemma3 | 268M | 0.9944 | 8/9 |
| `shebxyd/gemma-3-270m-muda-rag-gguf` | gemma3 | 268M | 0.9982 | 8/9 |
| `sweetpapa/anti-phish-gemma-3-270m-test1` | gemma3 | 268M | 0.9929 | 8/9 |
| `unsloth/functiongemma-270m-it-GGUF` | gemma3 | 268M | 0.9944 | 8/9 |
| `unsloth/gemma-3-270m-it-GGUF` | gemma3 | 268M | 0.9918 | 9/9 |
| `victor/functiongemma-agent-gguf` | gemma3 | 268M | 0.9965 | 7/9 |
| `matrixportalx/gemma-3-270m-it-tr-GGUF` | gemma3 | 268M | 0.9906 | 9/9 |
| `oyekamal/molde-tiny` | gemma3 | 268M | 0.9934 | 9/9 |
| `QuantFactory/gemma-3-270m-it-GGUF` | gemma3 | 436M | 0.9906 | 9/9 |
| `ggml-org/gemma-3-1b-it-GGUF` | gemma3 | 1000M | 0.9975 | 9/9 |
| `lmstudio-community/gemma-3-1B-it-qat-GGUF` | gemma3 | 1000M | 0.9984 | 8/9 |
| `afrideva/Tinystories-gpt-0.1-3m-GGUF` | gpt2 | 7M | 1.0000 | 8/9 |
| `PrunaAI/gpt2-GGUF-smashed` | gpt2 | 163M | 1.0000 | 6/9 |
| `QuantFactory/gpt2-GGUF` | gpt2 | 163M | 1.0000 | 6/9 |
| `ggml-org/tiny-llamas` | llama | 24M | 0.9989 | 8/9 |
| `QuantFactory/SmolLM-135M-GGUF` | llama | 135M | 0.9993 | 9/9 |
| `bartowski/SmolLM2-135M-Instruct-GGUF` | llama | 135M | 0.9987 | 8/9 |
| `nisten/Biggie-SmoLlm-0.15B-Base` | llama | 152M | 0.9926 | 8/9 |
| `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF` | llama | 362M | 0.9929 | 9/9 |
| `dcostenco/smollm2-360m-aac-watch` | llama | 362M | 0.9984 | 8/9 |
| `bartowski/Llama-3.2-1B-Instruct-GGUF` | llama | 1236M | 0.9973 | 7/9 |
| `Qwen/Qwen2-0.5B-Instruct-GGUF` | qwen2 | 494M | 0.9978 | 9/9 |
| `bartowski/Qwen2.5-0.5B-Instruct-GGUF` | qwen2 | 494M | 0.9923 | 7/9 |
| `unsloth/Qwen2.5-Coder-0.5B-Instruct-GGUF` | qwen2 | 494M | 0.9992 | 9/9 |
| `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | qwen2 | 630M | 0.9949 | 8/9 |
| `Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF` | qwen2 | 630M | 0.9995 | 8/9 |
| `pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf` | qwen3 | 294M | 0.9998 | 6/9 |
| `mradermacher/Qwen3-0.6B-Base-GGUF` | qwen3 | 596M | 0.9920 | 8/9 |
| `unsloth/Qwen3-0.6B-GGUF` | qwen3 | 596M | 0.9945 | 7/9 |
| `geoffmunn/Qwen3-0.6B-f16` | qwen3 | 752M | 0.9945 | 7/9 |
| `ggml-org/Qwen3-0.6B-GGUF` | qwen3 | 752M | 0.9945 | 7/9 |
| `mradermacher/Qwen3Guard-Gen-0.6B-GGUF` | qwen3 | 752M | 0.9906 | 9/9 |
| `tensorblock/tiny-random-stablelm-GGUF` | stablelm | 35M | 0.9997 | 8/9 |
| `tensorblock/tiny-random-starcoder2-GGUF` | starcoder2 | 123M | 0.9990 | 9/9 |

## PART

- `PrunaAI/openai-community-gpt2-GGUF-smashed`: the next word is not llama.cpp's on 3 of 9 texts. The unpacked weights are nearer OpenAI's original
  (0.976 to 0.995, centred cosine) than llama.cpp's own run of the file (0.926 to 0.983).
- `QuantFactory/tinyllama-15M-alpaca-finetuned-GGUF`, `M4-ai/TinyMistral-248M-v2-Instruct-GGUF`: every score of their tokenizer is -1000, so the file doesn't
  say which merge comes first, and a few words are cut otherwise than in llama.cpp.

## Found on the way, fixed

| Fault | |
|---|---|
| A header without `attention.head_count_kv` left the heads of q and k in the wrong order: answers were nonsense, without an error | `ggml-org/tiny-llamas` |
| The tokenizer kind `gemma4` (`granite-embed-multi-311m`) was not known | 3 Gemma fine-tunes |
| GPT-2 didn't export: its attention isn't told the positions ExecuTorch's kernels need, so it takes standard operators | 2 |
| Llama 3 without `add_bos_token` in its header: a plain text (not a chat) began without its first token, which llama.cpp adds | `bartowski/Llama-3.2-1B-Instruct-GGUF` |
| A padding token outside the vocabulary; tensors of four dimensions; learned positions other than 1,024 | 3 |

## Refused

LFM2 (its layers look at the values they are given, which `torch.export` can't trace), embedding models and rerankers (they write no text; an ONNX export opens with `initModel`), speech models, LoRA adapters, a file that is one of
several layers, and headers that don't say all of their model. `errors.txt` has the message of each.

## Where to look

`results.tsv`: one line a model (`convert_s` was timed with other conversions running, so it is long). `runners/`: `runner_g.py` (several at once),
`g.kts` (one model), `lcside.py` and `pteside.py` (llama.cpp and the program on the same texts), `report_g.py`.
