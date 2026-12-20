# Next fixes (asked 2026-12-20, after the 200-model ONNX run and the big-LLM round 2)

The results and failure messages are in `onnx/*/results.tsv`; the last run of a repo counts. The merge order is
onnx100, rerun, rerun2, onnx200, rerun3, rerun4 (see `onnx/runners/update_list2.py`, which also rewrites
`../ONNX_MODELS.txt`). A test run imports into a scratch AMP with `--amp`, runs `onnx/runners/test.kts`, and deletes
the model. The guard stops a run at 6 GB of RAM or under 3 GB of free disk. Keep that guard: never run anything that
needs 6 GB or more. When done, rerun the affected models, regenerate the list, and commit on branch `model-tests`.
Do not push.

## 1. Decoders with a KV cache: a generation loop in initMod (13 models)

The check now passes (empty cache `[1, heads, 0, dim]`), but the answer fails with "has an input 'position_ids' /
'past_key_values.0.key' that text can't fill". That message is thrown in `builderImplement/onnxModel.kt:95`, and the
same pattern exists in `imported/DjlModel.kt:137` and `conversion/NativeModel.kt:94`.

Needed: when a session takes `past_key_values.*` (or `position_ids`), `inference(chat JSON)` runs a loop.
1. Apply the chat template from `tokenizer_config.json`.
2. First step: the whole prompt, with `attention_mask` all ones, `position_ids` 0..n-1, and an empty past.
3. Each later step: one token, the `present.*` outputs fed back as `past_key_values.*`, the position and the mask
   grown by one.
4. Use greedy decoding, or `temperature` and `max_tokens` from the JSON, and stop on `eos_token_id` from
   `generation_config.json` or `config.json`.

Some exports take float16 past values (q4f16), so make float16 tensors there too (see fix 4). The check's own text
probe ("hello, is this on?") must use the loop too: Llama-3.2-1B-q4f16 and Phi-3.5-web fail the check on it.
- Models:
  - onnx-community: Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, SmolLM2-135M-Instruct-ONNX-MHA,
    gemma-3-270m-it-ONNX, gemma-3-1b-it-ONNX, Qwen3-0.6B-ONNX, Qwen3-1.7B-ONNX, Llama-3.2-1B-Instruct-q4f16,
    Phi-3.5-mini-instruct-onnx-web;
  - Xenova: distilgpt2 (no position_ids, no mask), llama2.c-stories15M, Qwen1.5-0.5B-Chat (decoder_model_merged);
  - microsoft/Phi-3-mini-4k-instruct-onnx-web.

## 3. tokenizer.json the tokenizers library can't read (6 models)

DJL `ai.djl.huggingface:tokenizers:0.31.0` (`runtime/build.gradle.kts:72`) bundles an older Rust `tokenizers`.

| Error | Models |
|---|---|
| "untagged enum ModelUntagged at line 96" | Xenova/mms-tts-eng |
| "untagged enum PostProcessorWrapper at line 54" | onnx-community/Kokoro-82M-v1.0-ONNX, onnx-community/Kokoro-82M-ONNX, zaakirio/kokoro-ru |
| "untagged enum PreTokenizerUntagged at line 136" | onnx-community/Supertonic-TTS-2-ONNX |
| "Token `ଙ` out of vocabulary at line 360454" | Xenova/m2m100_418M |

First see whether a newer DJL tokenizers reads them. Otherwise rewrite the JSON before loading: map the newer
post-processor and pre-tokenizer forms to ones it knows, and drop merges whose tokens aren't in the vocabulary.
Look at each file's failing line first. Kokoro and Supertonic are TTS: getting their text into ids is the goal.

## Single-file models the test asked as pairs (4 models)

"this model is one session, not an encoder and decoder pair" comes from my test (`onnx/runners/test.kts`, group
"pair" from the task). These models are:
- PaddlePaddle/PP-OCRv5_mobile_det_onnx and PP-OCRv6_small_rec_onnx: tensor models;
- Wespeaker/wespeaker-voxceleb-resnet34-LM: a speaker embedding;
- pszemraj/long-t5-tglobal-base-sci-simplify: encoder and decoder in ONE session, taking input_ids and
  decoder_input_ids and giving logits.

Fix the test: choose the answer by what initMod opened (a pair or one session), not by the task. For long-t5, give
initMod a one-session seq2seq loop: input_ids fixed, decoder_input_ids grown from `decoder_start_token_id`, greedy
until eos. Then it answers text.

## 4. float16 inputs: the chat feeds float32 (3 models, plus the q4f16 ones in 1)

microsoft/Phi-3-mini-4k-instruct-onnx, Phi-3-mini-128k-instruct-onnx and Phi-3.5-mini-instruct-onnx fail the
check "on a short chat" with "Unexpected input data type. Actual: (tensor(float)), expected: (tensor(float16))".

Every feed must take the type the session declares: float16 and bfloat16 too, converted from float. Look at where
the GenAI chat builds its feeds (`window/controller/runtime/TextModels.kt`, `initMod/ModelSupport.kt`, the check in
`modelLoaders/ModelChecks.kt`), and at `zeroFeeds` in ModelChecks, which returns null for float16 today. ORT Java:
`OnnxTensor.createTensor(env, ShortBuffer, shape, OnnxJavaType.FLOAT16)` with `Float.floatToFloat16`.

## Last: big LLMs, the export in shards (AmieConversion `amieconv/llm.py`)

Round 2 (`big/round2/`): loading and quantizing a layer at a time fits. Then strict `torch.export` copies the
quantized weights while Dynamo traces: 1,366 `aten::clone` calls, 1.4 GB for Qwen2.5-0.5B. Qwen2.5-1.5B passes 6 GB
there; it holds 3.8 GB before the export for 1.9 GB of weights. Non-strict export copies nothing but fails in
`run_decompositions` on torchao's tensors ("expected compiled_fn to be GraphModule").

Asked: split the model into shards so that no step holds every weight (plus a copy) at once. Ways to try, cheapest
first. Measure each with `big/runners/prof4.py` (it stops at 6 GB).
1. Trace with the weights on the meta device or as fake tensors (nothing to copy), then put the real quantized
   weights into the ExportedProgram's state_dict a shard at a time, before lowering.
2. Find the clone's caller (`big/runners/exprof3.py` printed no stacks; try `TORCH_LOGS` or a breakpoint on
   `aten::clone` via `torch.library`), and stop it: for example, mark the weights as buffers or constants it
   doesn't copy.
3. Export the decoder as several programs (embeddings, groups of layers, head) that run one after another. This
   changes the runtime: `initModOptim` / TextOptim would chain the methods.

Test the result on Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, Qwen3-1.7B, then the 3B ones. Free disk decides
whether 3.8B and up can run at all: they need 11.7–12.2 GB free.
