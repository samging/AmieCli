# Model tests, 2026-12-20 (macOS arm64, 16 GB)

Logs of the compatibility runs behind `../ONNX_MODELS.txt` and `AmieConversion/llm2pte/SUPPORTED_MODELS.txt`.
Each model was imported into a scratch AMP, opened, asked one thing of its kind, then deleted. A run was stopped
at 6 GB of RAM or under 3 GB of free disk. `scratch/` stands for the scratch folder the runs used.

- `onnx/` — 200 ONNX models through `initModel`.
  - `onnx100/`, `onnx200/`: the two batches of 100 (`models.tsv` the list, `results.tsv` one row each).
  - `rerun*/`: models run again after a fix. The last run of a repo counts.
    - `rerun`: the import sizes (`.onnx_data`).
    - `rerun2`: tensor-only and image-pair probes, open sizes.
    - `rerun3`: an empty KV cache for decoders.
    - `rerun4`: two my test script got wrong.
  - `runners/`: the test script, the per-model Kotlin script, and `update_list2.py`, which writes `ONNX_MODELS.txt`.
- `big/` — text models over 1B through `initModelOptimized` (ExecuTorch export).
  - `round1/`: the old whole load.
  - `round2/`: the streamed, chunk-quantized load with the export in its own process.
  - `runners/`: the test and the memory profilers (`prof*.py`, `exprof*.py`, `leak.py`).
- `vision/` — 156 image models through `initModel` and `initModelOptimized`, 2026-12-25, with a page of its own.
- `text/` — 617 text and embedding models through `initModel`, checked against Python and clustered, 2026-12-26, with a page of its own.
- `gguf/` — 54 GGUF repos through `initModelOptimized`, checked against llama.cpp, 2026-12-27, with a page of its own.
- `gguf-500/` — 532 more, up to 8B, the same way, 2026-12-27 and 28, with a page of its own.
- `chain*.sh` — the order the runs were queued in.

Columns of an ONNX `results.tsv`, in order:
1. repo
2. group
3. task
4. model type
5. MB
6. peak GB
7. result
8. stage
9. seconds
10. what it answered, or why it failed
