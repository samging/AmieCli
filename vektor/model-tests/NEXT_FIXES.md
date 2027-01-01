# Next fixes (asked 2026-12-20, after the 200-model ONNX run and the big-LLM round 2)

The results and failure messages are in `onnx/*/results.tsv`; the last run of a repo counts. The merge order is
onnx100, rerun, rerun2, onnx200, rerun3, rerun4, rerun5, rerun6 (see `onnx/runners/update_list2.py`, which also
rewrites `../ONNX_MODELS.txt`). A test run imports into a scratch AMP with `--amp`, runs `onnx/runners/test.kts`, and
deletes the model. The guard stops a run at 6 GB of RAM or under 3 GB of free disk. Keep that guard: never run
anything that needs 6 GB or more. Commit on branch `model-tests`. Do not push.

## Status, 2026-12-20 evening

The ONNX fixes below are done. rerun5 ran the 26 affected models (21 passed); rerun6 ran the 5 left after the last
fixes, and all 5 passed. 178 of 200 pass now (152 before); all 10 decoder-only exports and the 8 text-generation
builds in the list pass.

| Fix | Where | Result |
|---|---|---|
| 1. KV-cache decoders: a generation loop | `runtime/TextModels.kt` (OrtDecoder, TextSetup.hub, TextModel.hub), `builderImplement/onnxModel.kt`, `imported/DjlModel.kt`, `conversion/NativeModel.kt` | the 13 models answer: Qwen1.5/2.5/3, Gemma 3, SmolLM2, Llama 3.2 q4f16, Phi-3/3.5 web builds, distilgpt2, llama2.c |
| 3. tokenizer.json from a newer `tokenizers` | `imported/ModelText.kt` (`compatible`): untyped models, a WordLevel unk, out-of-vocab merges dropped, TemplateProcessing pair, FixedLength → Split | the 6 load on DJL 0.31.0 (0.41.0 only fixed Supertonic, so no upgrade) |
| Single-file encoder and decoder | `test.kts` answers by what initModel opened; `onnxModel.seq2seq()` greedy loop; padded to `global_block_size` (LongT5) | PP-OCR ×2, wespeaker, long-t5 pass |
| 4. float16 and bfloat16 feeds | `modelLoaders/OrtFeeds.kt`, used by the decoder, the text and tensor paths and the zero probe | Phi-3-mini 4k/128k and Phi-3.5 GenAI builds answer |
| Kokoro's zero probe | `ModelChecks.zeroFeeds` fills `speed` and `scale` inputs with 1, as it does masks | Kokoro ×3 pass |

Two things found on the way:
- onnx-community's Llama-3.2-1B-Instruct-q4f16 can't take its own cache back: ONNX Runtime fails with "Shape mismatch
  attempting to re-use buffer {1,1,2048} != {1,2,2048}" in a Cast inserted into `repeat_kv`, even one token at a
  time, with memory patterns off and at every graph optimization level (ORT 1.31 Java and 1.32 Python). The export
  gives two lengths one name. OrtDecoder falls back on that error, once per model, to reading the whole text again
  each step with an empty cache. That is slower, but it answers.
- distilgpt2 is a base model: it answers "Name three colors." with newlines only (empty), and continues a sentence.

Unit tests: `DecoderFeedsTest` (9), with `ModelChecksTest`, `NoTokenizerTest`, `TokenizerScanTest`, all pass.

## Still open

- `jinaai/ReaderLM-v2` (a Qwen2 decoder-only export, 1.5B) failed before the loop existed and wasn't run again.
- The other 19 failures in `../ONNX_MODELS.txt` ("why the others did not pass"): no tokenizer.json in the repo (6),
  zero tensors refused in dynamic shapes (5), speech or OCR pairs whose encoder input the probe shapes wrong (4),
  inputs text can't fill (2), an operator the CPU provider lacks (1), the guard (1). Plus 3 not run, over 2 GB.

## Image models, 2026-12-25

`vision/README.md` has the results of 100 image models, what was fixed for them and what is open. The largest open one is
speed: ExecuTorch takes 1.5 times as long as ONNX Runtime on a full-precision image model at the median. 8-bit ones stay on
ONNX Runtime since then.

## Big LLMs: the export in shards (AmieConversion `amieconv/llm.py`)

Round 2 (`big/round2/`): strict `torch.export` copies the quantized weights while Dynamo traces (1.4 GB for
Qwen2.5-0.5B), and Qwen2.5-1.5B passes 6 GB there.

Done: way 1, tracing with fake weights. `export(..., fake=True)` builds the model under `FakeTensorMode`, quantizes
it there (qparams "affine", since "hqq_scale_only" is data-dependent), and traces it: nothing real is held or
copied. Just before `to_edge_transform_and_lower`, `_Fake.materialize` puts the real weights into the program a
module at a time: each Linear or Embedding is built alone from its shards and quantized as the model's was.

Measured with `big/runners/fake_compare.py` and `big/runners/prof5.py` (both stop at 6 GB):

| Model | Real export | Fake trace | Check |
|---|---|---|---|
| SmolLM2-135M-Instruct | 140 s, peak 4.08 GB | 168 s, peak 3.96 GB | same logits (cosine 1.000000, max diff 0) |
| Qwen2.5-0.5B-Instruct | stopped at 6 GB | 242–293 s, peak 3.3 GB (prof5) / 5.96 GB (process tree) | the .pte answers "Sure, I can name three colors for you…" |
| Qwen2.5-1.5B-Instruct | stopped at 6 GB | stopped at 6 GB in lowering | — |

Where the 1.5B goes (prof5): tracing holds 0.9 GB. After materialize the process holds 4.07 GB for weights of about
1.9 GB. Lowering (XNNPACK partitioning, its `ep.module()` calls and `torch.export` #3–#6) adds about 2 GB and
crosses 6 GB. For 0.5B, materialize's weights are 0.68 GB (int8 0.59, scales 0.06, zero points 0.02), but the process
grows by 1.3 GB. `malloc_zone_pressure_relief` gives none of it back, so it is held, not free pages.

Next, in this order:
1. Find the 0.6 GB (0.5B) / 1.2 GB (1.5B) that materialize holds beyond the weights. Candidates: the float32 copy of
   each module before quantizing kept alive (`holder`, `alone`, or torchao's chunked quantization), and the
   safetensors handles of `_Streamed`. Count live tensors after materialize with `gc.get_objects()`.
2. Lowering copies weights into the XNNPACK blob (named data) while the program still holds them. Look for a way to
   release each delegated constant from `ep.state_dict` once it is serialized, or to materialize per partition.
3. Then try Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct and Qwen3-1.7B again. Make `fake=True` the default
   and wire it into the app only once the 1.5B ones fit. The 3B models need 11.7–12.2 GB free disk.

Way 3, several programs chained by `initModelOptimized`, is still the fallback if lowering can't be brought under 6 GB.
