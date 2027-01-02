```
▄▄ ▄▄ ▄▄▄▄▄ ▄▄ ▄▄ ▄▄▄▄▄▄ ▄▄▄  ▄▄▄▄
██▄██ ██▄▄  ██▄█▀   ██  ██▀██ ██▄█▄
 ▀█▀  ██▄▄▄ ██ ██   ██  ▀███▀ ██ ██
```

# Vektor

An interpreter for Kotlin scripts that train, ask, group and serve intent models. It works like the Python
interpreter: a prompt, script files, `-c`, and a command for every feature. The script's functions (`initModel`,
`modelBuilder`, `group`, `log`, ...) are in scope with nothing to import, and everything a script makes,
a model, a group, a package, an env, lives in one folder, the AMP, for the next script to use.

Vektor is open source under the Apache License, Version 2.0: [LICENSE](../LICENSE) at the repository root. What it carries of others
is in [NOTICE](../NOTICE).

## Install

The zip of a [release](https://github.com/samging/AmieCli/releases) runs as it is, with a JDK 25: unpack it and start `vektor/bin/vektor`, on Windows
`vektor\bin\vektor.bat`. Its `sharedLibrariesImport.sh --envs` installs the converters.

From the source, `install.sh` builds the interpreter and puts it on the PATH: the distribution under `~/.local/lib/vektor`, and
`~/.local/bin/vektor` linked to it. An install of an earlier version is replaced.

```
vektor/install.sh
```

`--prefix /usr/local` installs it for every user (build as yourself first, then `sudo` it with `--no-build`);
`--uninstall` takes it out again. A JDK 25 is needed, to run as well as to build, and `vektor` finds one on its own:
`VEKTOR_JAVA_HOME`, `JAVA_HOME` when it is one, the Mac's `java_home`, Homebrew's `openjdk@25`, sdkman's, `/usr/lib/jvm`,
or one Gradle downloaded.

From the checkout, the launcher in its `bin` runs it without installing, building it the first time and
again when the sources changed:

```
bin/vektor --version
```

`vektor/install.sh --envs` also installs the converters `initModelOptimized` uses (about 1.3 GB, 1.9 GB on a Mac with CoreML's, 3.2 GB on Apple silicon with MLX's too; needs
[uv](https://docs.astral.sh/uv/)). Each converter's `installer.txt` names its install script and they run side by side; it
says which worked, shows the end of the log of any that didn't, and converts a small model as a check. Without a checkout,
`curl -sSf https://raw.githubusercontent.com/samging/AmieCli/main/vektor/install.sh | bash -s -- --envs` fetches the source first.

`./gradlew :vektor:installDist` builds it by hand into `vektor/build/install/vektor`, the folder `install.sh`
copies; `./gradlew :vektor:distZip` zips the same into `build/distributions`, to unpack anywhere.

The AMP folder is `~/Library/Application Support/Vektor/AMP` on macOS, `%APPDATA%\Vektor\AMP` on Windows and
`~/.local/share/vektor/AMP` elsewhere; `VEKTOR_AMP_DIR` or `--amp <folder>` names another, made when it doesn't
exist. The BERT encoder every intent model trains on is read from `AMP/models/bert/bge`, or from the folder
`VEKTOR_MODELS_DIR` names. When neither has it, the first intent model that is built or opened downloads it from Hugging Face
([BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5), 416 MB, once); `VEKTOR_ENCODER_DOWNLOAD=no` downloads nothing and says where to put it.

### Runtimes and model checks

`initModel("name")` opens every model as it is, ONNX on ONNX Runtime; it takes no runtime and converts nothing. The
files `convertModel` writes that are no `.pte` run on it too, on AmieConversion's runtimes: an `.mlpackage` on CoreML
(macOS) and an AOTInductor `.pt2` on libtorch, by path or as an imported model's folder. A `.pte` is refused there
(`initModelOptimized` runs it), and so is an ExportedProgram `.pt2`, which runs nowhere as it is.
`initModelOptimized("name")` runs the model on ExecuTorch when it can be. [AmieConversion](https://github.com/samging/AmieConversion/tree/CoreML)
digests it first (the ONNX IR version and opsets, its inputs and outputs, its operators) and its rules plan the route;
initModelOptimized decides with a `when` on that plan:

```
digest -> plan -> when (plan.route(PTE)) {
    open   -> ONNX -> ExportedProgram .pt2 -> .pte + .ptd (a .pt2 -> .pte + .ptd, a .pte as it is), checked, on ExecuTorch
    closed -> ONNX Runtime, as initModel opens it, with the reasons in the console
}
```

An ONNX model that computes in 8-bit integers (`model_quantized.onnx`, `model_int8.onnx`) stays on ONNX Runtime and isn't
converted: ExecuTorch took 4 to 290 times as long on the 45 measured (`model-tests/vision`). For ExecuTorch, import the
full model (`hf import <repo> --take onnx/model.onnx`); `convertModel` still converts an 8-bit one by hand.

A GGUF's program holds a text and its answer together up to 4096 tokens, fewer when the model was made for fewer or when
their cache would take more than an eighth of the machine's memory. The cache is whole from the start (Qwen3 8B: 0.3 GB
for 1024 tokens, 1.2 GB for 4096), so ask for what you need: `initModelOptimized("qwen3-8b", sequenceLength = 16384)`. A program
kept from before is used while it holds as many tokens as are asked for, and is converted again when it holds fewer.
Converting takes up to 5.5 bytes of disk a parameter while it runs (45 GB for an 8B model): with less free it is refused
before anything is written, with how much to free. A program bigger than the machine's memory opens with a warning.

A conversion or a check that fails also sends an ONNX model to ONNX Runtime, and is remembered, so the next open goes
there at once. The program is kept in `AMP/models/ptdPte/<name>` (see "Where models are" below) and never converted
again while its source is unchanged; only the ExportedProgram between is cached in `~/.cache/modelrt`. Shapes are fixed by the conversion: `inputShape` pins the first input, and the rules give every open
dimension a size (batch 1, `sequenceLength` tokens, 128 by default, for a text model's ids and mask). A text model
takes text through its `tokenizer.json`, padded or cut to that length. `backend` is `"xnnpack"` (default) or
`"portable"`, `dtype` `"float32"`, `"float16"` or `"bfloat16"`. The first open of a program checks it: it must answer
as its source does (ONNX on ONNX Runtime, a `.pt2` in PyTorch; relative to the output's scale when the source computes
in float16), then pass the checks below; the record is kept in `AMP/models/checks.json` under the program.

A text model of `AMP/models/text` (qwen3-0.6b, llama3.2-3b) is an ONNX Runtime GenAI build: its 4-bit weights are
in an operator of ONNX Runtime's own (`MatMulNBits`) that no converter reads. `initModelOptimized("qwen3-0.6b")` exports its program from the Hugging
Face weights it was built from instead (AmieConversion's `llm2pte`): the KV cache inside the program (1024 tokens,
prompt and answer), int4 linear layers on XNNPACK. It is kept in `AMP/models/ptdPte/<name>`, checked once against the
original weights in float32, and answers as `initModel`'s text model does: same tokenizer, chat format and sampling. A
model whose weights the app doesn't know takes `initModelOptimized("name", from = "owner/repo")`; a gated repo (Llama, Gemma)
needs `HF_TOKEN` and its licence accepted on the Hub. The check tells a broken program from a less exact one:

```
broken      another vocabulary, NaN, or logits under cosine 0.80   -> removed, noted in checks.json; the model runs on ONNX Runtime
less exact  logits under cosine 0.95, or a next token outside the
            original's best 5 (int4 weights cost a small model more) -> kept and run, with a warning each time it opens
exact       the rest                                               -> kept and run
```

Supported, exported and answering: Qwen2.5 (0.5B), Qwen3 (0.6B), SmolLM2 (135M with a warning, 360M), TinyLlama 1.1B,
OLMo-2 1B and Pythia (a base model, it continues text); very roughly 65,000 Hugging Face models of these families have
under 2B parameters (Qwen2.5 and Qwen3 ~38,000, the Llama architecture ~22,000, GPT-NeoX ~4,600, OLMo-2 ~500); ONNX
models on ONNX Runtime are estimated and listed to check in [ONNX_MODELS.txt](ONNX_MODELS.txt). GPT-2 and LFM2 don't export (torch.export can't trace their layers), and a repo without a
`tokenizer.json` (OPT) can't be tokenized. Exporting and checking load the original weights in float32, about 4 bytes a
parameter: OLMo-2 1B (1.48B) peaked at 5.0 GB, Qwen2.5 1.5B passed 6 GB. The full list, with times and answers, is
[AmieConversion/llm2pte/SUPPORTED_MODELS.txt](https://github.com/samging/AmieConversion/blob/CoreML/llm2pte/SUPPORTED_MODELS.txt).

A **GGUF** (Gemma 3, Qwen, Llama, SmolLM2...: llama.cpp's file) goes the same way, from the file alone: its header has the
architecture, the tokenizer and the chat template.

```
vektor hf import unsloth/gemma-3-270m-it-GGUF --model-name gemma     # its 8-bit file, unless --take names another

val gemma = initModelOptimized("gemma")                              // gemma.gguf -> .pt2 -> .pte, once, then opened from AMP/models/ptdPte
gemma.answer("What is the capital of France?")
```

A `.gguf` outside AMP opens as a file, `initModelOptimized(File("gemma.gguf"))`, and `convertModel("gemma", convert.PT2)` or `PTE` writes the file by hand;
`MLPACKAGE` and `AOTI` make a text model `initModel` opens, up to 1.5B parameters: in float, for 512 tokens (`sequenceLength`), all read again for each one. The program is
checked once against the GGUF's own weights in float32. Up to 1.5B parameters its linear layers are kept in 8 bits, above in 4.
While it converts, the weights stay on the disk, in files of up to 1 GB, and end in `.ptd` files beside the `.pte` (`gemma.ptd`,
`gemma.1.ptd`...): converting Qwen3 0.6B takes 2.7 GB at most. Keep them together.
A file split in parts, an architecture or a tokenizer the app doesn't know is refused with what it is. It needs `llm2pte`
(`AmieConversion/setupEnvs.sh llm2pte`).

**On the GPU.** `--gpu` (`vektor --gpu main.kts`, `withInterpreter("--gpu") { }`) has `initModelOptimized` run a text model, from a GGUF or its
Hugging Face weights, on MLX, which is ExecuTorch's way to the GPU of a Mac with Apple silicon, M1 to M5:

```kotlin
withInterpreter("--gpu") {
    println(initModelOptimized("gemma-3-270m-it-GGUF").predict("What is the capital of France?"))
}
```

It is a program of its own, converted and checked on the first open and kept in `AMP/models/mlx/<name>`. It needs the converter
`llm2mlx`, which `vektor/install.sh --envs` installs on such a Mac (`AmieConversion/setupEnvs.sh llm2mlx` does alone); no Xcode, and no environment variable.
On an Intel Mac, Linux and Windows, or when MLX can't run the model, it runs on the CPU and the console says why. ONNX models
take `initModel` and the same `--gpu`: ONNX Runtime's WebGPU, on Metal on a Mac, Vulkan on Linux and Direct3D 12 on Windows.

On Linux and Windows (x86-64, and Linux on arm64) the first model opened with `--gpu` downloads that part of ONNX Runtime, 6 to 18 MB, once, into
`AMP/cache/ort`. Linux needs the graphics card's Vulkan driver and the loader beside it (on Debian and Ubuntu
`apt install libvulkan1 mesa-vulkan-drivers`, or NVIDIA's own driver). A machine without a network is given the library, from the
Python package `onnxruntime-ep-webgpu` 0.6.0, with `VEKTOR_OPTS=-Dvektor.webgpu.lib=<file>`.
On Linux the answers are tested over Vulkan at every change; on Windows only that it loads, since no machine with a GPU tests it there yet.

**Its CPU threads.** A program runs on as many threads as the processor has fast cores, and on a Mac whose slow cores ExecuTorch
takes for fast ones (an M5) on half as many again as the fast ones: 6 there. More made them wait for each other. `--threads N` says
another number, for the command (`vektor --threads 4 main.kts`), a block or one call, `initModelOptimized("gemma", "--threads", "4")`
from Kotlin and Java; `getStatus()` says what a model has. The answer is the same with any number.

**A model that is big for the machine.** To run, ExecuTorch packs a program's weights once more, the way the processor reads
them fastest, and `initModelOptimized` keeps that in memory. `initModelBounded` keeps it in a file and maps it from there, so the
system drops it when another program needs the memory and reads it again. It answers the same, to the bit:

```kotlin
val qwen = initModelBounded("qwen3-8b")      // 0.7 GB of memory of its own where initModelOptimized takes 5.4 GB
```

It takes what `initModelOptimized` converted and checked, and the other way round. The first open writes the file, about as big as
the program, hidden beside it in `AMP/models/ptdPte/<name>` (in `AMP/models/.packed` for a program elsewhere); later ones use it
and answer sooner. It is made again when the program changes, and goes with it; deleting it only makes the next open slower.
What `initModelBounded` returns is always bounded: an imported model that runs on ONNX Runtime only, or a disk without room for the
file, is refused with the reason. On a machine without memory for the weights it reads them from the disk for every token, which is slow.
Converting a model the first time takes the memory converting takes. macOS and Linux.

A model of `modelBuilder` is opened bounded too, and stays on ONNX Runtime. Nearly all of it is the BERT encoder under its head, and
that is what is mapped: a program with one took 141 MB in place of about 650, with the same scores. Its file is in `AMP/models/.packed`, 776 MB
for the encoder that comes with Vektor, one for all the models on it. Writing it, the first time, takes about 1 GB of memory for a few seconds.

**Text from pictures.** A GGUF with a projector beside it (`mmproj-….gguf`) reads pictures too: Granite Docling (documents) and
SmolVLM 256M and 500M (questions about a picture) so far. The import brings the projector along, and both become one program.

```
vektor hf import ggml-org/granite-docling-258M-GGUF --model-name docling

val docling = initModelOptimized("docling")
docling.answer("page.png")                                           // the page's text, a table's cells between bars
```

A question goes behind the file: `smolvlm.answer("photo.jpg What is this?")` (a path with spaces in quotes). In a chat request a
message's `content` may have parts, as elsewhere: `{"type": "image_url", "image_url": {"url": "page.png"}}`, a file's path or a `data:` URL;
nothing is fetched from the web. `"response_format": {"type": "doctags"}` gives Granite Docling's own tags, with where each part is on the page.
It reads png, jpeg, gif and bmp, and keeps 4096 tokens, the picture's (up to about 1150) and the answer's. A model that repeats itself
on a picture is stopped, and tries once more with the picture gray and evened. A projector of another kind is said, and the GGUF
opens as a text model.

`convertModel("name", to)` converts by hand, to `convert.PT2`, `PTE`, `MLPACKAGE` (CoreML) or `AOTI` (a `.pt2` package
compiled for this machine by AOTInductor, the ahead-of-time compiler of PyTorch's TorchInductor), kept in `AMP/models/<type>/<name>` as initModelOptimized keeps its programs, or into the file or folder given as
`output`, with the model's `config.json` and tokenizer beside it. Each of the four is made from ONNX, a TorchScript `.pt`, a GGUF, and
(but for `PT2`) an ExportedProgram `.pt2`. A `.pt` says no image size: give `inputShape`, or it is 224 unless its configs say. What the digest rules out is refused before anything converts, with the reasons. Every model it writes is loaded on
its runtime and must answer as its source does (ONNX on ONNX Runtime, a `.pt2` or `.pt` in PyTorch, a GGUF by its own weights) before it is returned
(CoreML within its float16); one that doesn't is deleted and refused. An ExportedProgram runs nowhere, so it is only
checked to be written.

A text generator converts from its full-precision ONNX file too, the one with `past_key_values` inputs, ONNX Runtime's attention operators
in it. The converted model has fixed sizes, so it goes without that cache: it reads the whole text again for each token, 512 of them unless
`sequenceLength` says otherwise (128 for a traced `.pt`). What comes out chats, opened by its path as well. `initModelOptimized` leaves
such an ONNX model on ONNX Runtime, which is faster with its cache. With a GGUF at hand convert that: only its `.pte` keeps a cache and
8-bit weights. One sentence written on a Mac with 16 GB, as measured on 2026-12-31:

| Model | From | `PTE` | `MLPACKAGE` | `AOTI` |
|---|---|---|---|---|
| SmolLM2 135M | GGUF | 138 MB, 0.3 s | 270 MB, 0.7 s | 543 MB, 4.1 s |
| SmolLM2 135M | ONNX | 541 MB, 9.7 s | 271 MB, 0.9 s | 545 MB, 4.8 s |
| Gemma 3 270M | GGUF | 270 MB, 0.3 s | 538 MB, 0.5 s | 1.1 GB, 2.7 s |
| Gemma 3 270M | ONNX | 1.1 GB, 7.2 s | 541 MB, 0.5 s | 1.1 GB, 2.7 s |
| Qwen3 0.6B | GGUF | 617 MB, 0.3 s | 1.2 GB, 2.2 s | 2.4 GB, 10.1 s |
| Qwen3 0.6B | ONNX | 2.4 GB, 19.4 s | 1.2 GB, 2.2 s | 2.4 GB, 9.4 s |

**Where models are.** Every model that is no intent, text or speech model has a folder of its type, `AMP/models/<type>/<name>`,
looked in this order: `onnx`, `pt` (TorchScript), `pt2` (ExportedProgram), `ptdPte` (ExecuTorch `.pte` + `.ptd`),
`mlpackage` (CoreML), `aoti`, `tensorflow`, `tflite`, then `gguf`, which `initModelOptimized` runs, and the formats nothing runs
yet (`safetensors`, `ptWeights`, `keras`). A Hugging Face import lands in the folder of its format, and the app sorts a folder copied into
`AMP/models/imported` (and what was there before) into its type when it starts. A name in several types is its first:
`initModel("bert")` opens `onnx/bert`, `initModelOptimized("bert")` runs `ptdPte/bert`, made from it.

A converted model carries a record of its source, `<file>.conversion.json`: every file it was made from (the ONNX
and its external data) with size, time and SHA-256, and the options. It is never converted again while that holds. A
source with another time is read whole and its SHA-256 compared first, so a copy or a touch converts nothing; only
changed content, a file gone or added, converts it again, in place. Other options are kept beside it as files of their
own (`bert-portable.pte`, `bert-seq256.pte`). A `.pte` put in `ptdPte/<name>` by hand has no record and is used as it
is. Every sort, conversion, change, touch and removal is a line of `AMP/models/changes.log`.

[AmieConversion](https://github.com/samging/AmieConversion/tree/CoreML) is a repository of its own, cloned beside this one;
`AmieConversion.commit` names the commit this source goes with, which `install.sh` and the build machines
(`fetchConversion.sh`) take. It is found at `MODELRT_ROOT`, else where `install.sh` put it
(`~/.local/share/vektor/addOn/converters`), else at `~/GitHubRepository/AmieConversion`. Where each converter is in there,
and its Python environment, is what its `installerGlobal.json` says, which is read again when it changes. Its `setupEnvs.sh` makes the
converters' environments and `cd kotlin && ./gradlew publishToMavenLocal` installs `modelrt:modelrt:0.3.7`, which this
build depends on. AOTInductor packages also need its `runtime/build.sh`, which builds `libaoti_runtime` against
AOTI4onnx's libtorch.

Every model is checked the first time `initModel` opens it with the files it has: zeros in the input shapes it declares,
a text of its kind, and, last, an answer in the background. A model that passes is recorded as checked in
`AMP/models/checks.json` and opens at once after that. A model that fails is closed and refused, then and on every
later `initModel`, until its files change (a rebuild, a new import, its quantized version) or `vektor model check <name>`
checks it again. `vektor model list` shows each model's check.

### Questions, vectors and masks

```kotlin
qa.answer("Where does Anna live?", about = "Anna lives in Berlin.")   // "Berlin:0.98"
rerank.answer("cat food", about = "What cats eat")  // the two scored together
m.answer("a cat") { v -> vectors += v }             // an embedding model: the text's vector, a FloatArray
m.answer("a cat", tokens = { t -> myIds(t) })       // a model whose repo ships no tokenizer.json
fill.answer("Paris is the <mask> of France.")       // "capital:0.87"
```

- A question answering model gives the words of the text, whole, with their probability; `run` gives up to three places.
  A text longer than the model takes is read in parts that overlap. When the text doesn't seem to say, the score is low
  and the console says so. In one text (`predict`, a served model): the question, then the text on the next line or after
  the question mark.
- The vector is pooled as the repo's `1_Pooling/config.json` says, the mean of its words without one, and has length 1
  unless the repo's `modules.json` leaves that out. Models imported before this keep the mean: import them again.
- `[MASK]`, `<mask>` or `___` is read as the model's own mask. Without one, the next word is guessed; a model that is
  not sure (under 0.3) asks for its mask by name.
- One score (a reranker) and labels that can hold together (`problem_type`) go through a sigmoid each.
- Any other text longer than the model takes is cut to its own limit, and the console says so.

### Photos

A model with one image input takes the path of a photo: `initModel("resnet-18").inference("cat.jpg")` answers
`label:probability` lines, most likely first, with the names of its `config.json`; `initModelOptimized`'s model does too. The
photo is resized, cropped and normalized as its `preprocessor_config.json` says, with Pillow's filters, into the size the
model declares; without that file, to 0 to 1. Sizes and channels a model leaves open are read from its first
convolution (1 for grayscale, 3, 4) and its configs. A detector's `pixel_mask` and `orig_target_sizes` are filled too.
For a model that is no classifier (detectors, masks, embeddings) the answer says what each output is, and `run(...)` gives
the numbers. jpg, png, gif and bmp are read.

## Try it

The starters, the scripts the app's Examples menu holds, come with Vektor: `vektor example` lists them by group, a title
prints one, `vektor run "<title>"` runs it. They run on a fresh AMP folder: the first one seeds the templates, a model
called `dummy` and `sample-intents.csv`. What follows is a run against an empty folder (`VEKTOR_AMP_DIR`), with the
BERT encoder under `VEKTOR_MODELS_DIR`.

```
$ vektor example
First steps
  Hello: log at every level
  Ask the dummy model
  A confidence gate
Models
  Train a model from a csv
  Train with your own heads
  ...
Functions
  Function: clean a text
  ...
vektor example "<title>" prints one, vektor run "<title>" runs it; they are in AMP/templates too (vektor template list)

$ vektor run "Hello: log at every level"
hello from main.kts
the same level as log
what the script produced, kept apart from chatter
how a problem looks (the error toggle turns on when a run fails)

$ vektor run "Ask the dummy model"
dummy "turn the lights on" -> lights 0.572
lights
dummy "turn the lights on" -> lights 0.572, weather 0.476, greeting 0.451
{lights=0.5722593, weather=0.4760026, greeting=0.4507023}
dummy "hello there" -> weather 0.608, lights 0.520, greeting 0.373
weather:0.6081904
lights:0.5195025
greeting:0.3731988
ModuleManifest(name=dummy, format=onnx, model=model.onnx, encoder=.../bert/bge, pooling=mean, ... labels=[greeting, lights, weather], ...)

$ vektor run "Train a model from a csv"
modelBuilder: 45 rows in, 45 kept; 3 labels: greeting 15, lights 15, weather 15
modelBuilder: training on 36 rows, validating on 9 (a 20% split); 4 heads to compare
modelBuilder: linear: accuracy 1.000 · macro F1 1.000 on validation (train accuracy 1.000, loss 0.0000, 2307 parameters)
...
modelBuilder: compared 4 heads by macro F1: linear 1.000 · dense[16] 1.000 · dense[32] 1.000 · dense[64, 16] 1.000
modelBuilder: chosen: linear, the best macro F1 on the validation rows (next: dense[16] 1.000)
Model 'intents' saved, load it with initModel("intents")
intents "switch off the kitchen light" -> lights 1.000
lights

$ vektor run "A group of models, asked together"
dummy "turn the lights on" -> lights 0.572
house "turn the lights on" -> lights 0.572 (dummy)
lights
...
dummy says lights
house "turn the lights on" -> lights 0.572 (dummy) · weather 0.476 · greeting 0.451
lights 0.5722593
weather 0.4760026
greeting 0.4507023

$ vektor run "Talk to Vektor"
Hello! How can I assist you?
The three most commonly recognized colors of the rainbow are **red**, **orange**, and **yellow**. ...
```

"Talk to Vektor" downloads a 500 MB chat model (Qwen3 0.6B) into `AMP/models/text/qwen3-0.6b` on its first run.

The dummy's scores are made up (it is there so a script has a model before any is trained); the one trained from the
csv answers for real. `vektor example "Ask the dummy model"` prints a starter's code to read or to copy into a file of
your own.

## The interface

`vektor` alone, on a terminal, opens on the interface: what holds now (sessions open, what is serving, the env, the AMP
folder), and a menu. Sessions, Serving, Groups and Packages are in it while there is something in them, and under
More... otherwise, with Resources, the examples, the recorded runs and the help. Choosing a line goes one screen in: to
the list, then to one thing, what is known of it and what can be done with it.

| Key | What it does |
|---|---|
| Up, Down, Tab, the wheel, or the mouse over a line | Moves to the line |
| Enter, a click | Chooses it |
| Right, Left | One screen in, one back; Esc goes back too, and so does a click on the way shown at the top |
| Any text, then Enter | Goes to the interpreter and runs there, as typed at the prompt: script, `:help`, `model list` |
| `/text` | Only the lines with that text; Esc shows all |
| Ctrl-R | Reads the AMP folder again |
| Ctrl-D, Ctrl-C twice | Leaves Vektor |

The Resources page says what the machine has left, what the models take together (Model pool), and under each process
the models loaded in it: the memory each took as it loaded, its runs (those `initModel` tries a model with included) and the time in them, and what uses it. An encoder
several models share is one line. The kernel counts memory by process only, so a model's figure is what its process grew
by while it loaded; `~` marks one that could not be measured (two loads at once, or no growth), where the size of its
files stands in. Memory that runs take later is in the process's figure, not the model's. A process's figure is its footprint, what Activity
Monitor calls Memory.

A green sign is what is open, answering or checked. At the prompt `:ui` comes back to the interface, with what
the lines defined still there. The bare prompt comes first, as it always did, with `-q` or `VEKTOR_UI=off`, after `-i`,
and in a window under 60 by 16; a pipe, a script, `-c` and every command never open the interface.

## The prompt

```
$ ./vektor
▄▄ ▄▄ ▄▄▄▄▄ ▄▄ ▄▄ ▄▄▄▄▄▄ ▄▄▄  ▄▄▄▄
██▄██ ██▄▄  ██▄█▀   ██  ██▀██ ██▄█▄
 ▀█▀  ██▄▄▄ ██ ██   ██  ▀███▀ ██ ██
vektor 1.2.0 (Kotlin 2.3.21) on OpenJDK 64-Bit Server VM 25.0.2, Mac OS X aarch64
:help  :ui  :api  :docs  :quit
>>> val m = initModel("greetings")
>>> m.predict("good morning")
greeting
>>> for (text in listOf("hi", "lights off")) {
...     log(m.scores(text))
... }
...
```

Each line is a piece of script, run in one interpreter kept from line to line: what a line defines (`val`, `fun`,
`class`, `import`) is there for the next, until `:reset`. A line that isn't whole waits at `...` for the rest; a blank
line sends a block whose brackets are closed. A command of vektor runs there too, without `vektor` before it: `session list`,
`model list`, `template save --name shout --path shout.kts`. A name you gave to a value of your own, `val model = ...`, is that value,
and only with one of the command's actions after it, `model list`, the command. The value a line ends with is printed. Lines are edited and recalled with
the arrow keys; the history is `~/.vektor_history`. Ctrl-C stops the line running or drops the block being typed, Ctrl-D
leaves. On a terminal the logo's KT, the prompt and the commands are Kotlin's purple, hints are grey, errors
are red; a piped output or `NO_COLOR` in the environment leaves everything plain.

| Command | What it does |
|---|---|
| `:help` | The commands |
| `:ui` | [The interface](#the-interface) |
| `:api [word]` | The script's functions, with the word in their name or description: `:api group` |
| `:docs` | The learn book, [learn/index.html](learn/index.html), in the browser (`./vektor docs`, `./vektor docs path` from the shell); online there is [the documentation](https://samging.github.io/Websites/vektor/index.html) |
| `:env [name]` | The env the lines run in; with a name, that env from now on |
| `:load file.kts` | Runs the file's lines here, so what it defines stays |
| `:session` | Every open session: models, groups, packages, templates in the background |
| `:config [x.jar]` | Package config files: every jar's and whether each is filled in, or one jar's keys; `key=value` sets keys; `:config --help` lists all of it |
| `:setup x.jar` | Asks for each config key of the jar with its hint; Enter keeps a value |
| `:terminate x` | Closes the model or session named x, or `#id`; `:terminate all` closes every one. A model that is answering goes on, and an `IllegalStateException` says so |
| `:runs` | The recorded runs of `main.kts`, `AMP/pluginDir/runs.jsonl` |
| `:reset` | Forgets what the lines typed here defined |
| `:clear` | Clears the screen |
| `:quit` | Leaves (`:exit`, `:q`, Ctrl-D) |
| `help`, `help(x)`, `quit` | The same without the colon, as python has them: `help(group)` is `:api group` |
| `model list` | Any command of Vektor, run here: `session list`, `env new prod`, `hf search bert`. With `vektor` before it too, as `vektor --help` needs it |

## Scripts

```
./vektor train.kts                 runs the file as main.kts
./vektor train.kts a b             with arguments: System.getProperty("vektor.args"), one a line
./vektor -c 'log(initModel("x").predict("hi"))'
./vektor -i train.kts              runs it, then the prompt, with its models still open
./vektor -e prod train.kts         in the env prod (AMP/env/prod), over the one the script names
./vektor -v train.kts              with the internal lines: the env sourcing, a build's phases, what the run used
./vektor run train.kts             the same as the bare file
```

The script's console goes to standard output, errors to standard error with the script's line
(`main.kts:12:5: ...`), and what `input()` reads is standard input. The exit code is 0 when the script finished, 1
when it failed and 2 for a command line Vektor can't read. A script that leaves a model serving keeps the process up
until Ctrl-C.

Every console line also goes to `AMP/logs.txt`. So does what a native library (ONNX Runtime, PyTorch, ExecuTorch, Core ML)
writes to standard error itself: vektor takes it off the terminal and `-v` shows it, as `native: …`. A program a script
starts with `inheritIO()` has its standard error there too; read it from the process instead. What a script writes to
`System.err` is shown as always.

## The script API in brief

Every call is written bare, `log("hi")`, and needs no import in a script; `:api` at the prompt lists them with their
signatures, and [docs/sandbox-scripting.md](../../docs/sandbox-scripting.md) in the repository is the full guide.

| Call | What it does |
|---|---|
| `log(x)`, `info`, `error`, `data` | A console line at that level; a list, a map or a model's answer is printed as such |
| `dataset("house-commands")` | Labeled texts people share in [VektorData](https://github.com/samging/VektorData), their test rows related: `modelBuilder("house-commands", dataset("house-commands"))`. Downloaded once into `AMP/datasets`, read from there after; `update = true` downloads it again |
| `readFile(File("train.csv"))`, `relate(train, File("test.csv"))` | A labeled csv with its text and label columns inferred; a test file for it to validate on. `log(readFile(File("train.csv")))`, `logInfo(...)` or `.info()` lays it out as pandas' `df.info()`, no `!!` needed |
| `modelBuilder("name", data)`, `modelBuilder("name", data, buildOptions(...))` | Trains and exports an intent model to `AMP/models/intents/<name>` |
| `fineTune("name", data)`, `calibrate("name", data)`, `versions("name")`, `rollback("name", 2)` | Teaches a model more, makes its scores honest, the heads it had |
| `validateMetrics("name")`, `metricsChart`, `metricsHistory`, `confusionMatrix`, `mistakes`, `suspects` | The stored validation as tables and ASCII charts |
| `initModel("name")` | A session of a model: `.predict(text)`, `.scores(text)`, `.answer(text)`, `.answer(text) { v -> … }` for a [vector](#questions-vectors-and-masks); a package jar when the name ends in `.jar`; a text, speech or imported model by its name; an encoder and decoder pair as `.encoder` and `.decoder`, two sessions a script wires, with `.encode(text or file)` (audio and images through its `preprocessor_config.json`), `.decoderFeeds(encoded, ids)`, `.startTokens(encoded)`, `.endToken`, `.tokens(text)` and `.text(ids)` |
| `sessionMod("name") { predict("hi") }` | A model to ask for one block |
| `group("name")` | The models of a group asked together: `.each(text)`, `.vote(text)`, `.combined(text)` |
| `importFromHuggingFace("owner/repo")`, `huggingFace.search("bert", format = "onnx")` | A model of the Hub imported into `AMP/models/<type>`, and the search |
| `importModel(File("/path/model.onnx"))` | An ONNX, TorchScript or TensorFlow model file or folder; `initModel(File(...))` opens one too and throws where this gives null |
| `initModelOptimized("name")`, `initModelOptimized("name", inputShape = longArrayOf(1, 8), backend = "portable")`, `initModelOptimized("bert", sequenceLength = 256)`, `initModelOptimized("tinyllama", from = "TinyLlama/TinyLlama-1.1B-Chat-v1.0")` | The model on ExecuTorch when its digest allows (ONNX -> `.pt2` -> `.pte` + `.ptd`, converted once, checked against its source), else on ONNX Runtime with the reason said; a text model exported from the Hugging Face weights `from` names, a less exact program run with a warning; it answers as `initModel`'s models do |
| `initModelBounded("name")`, `openModelBounded("name")`, `initModelBoundedForce("name")` | `initModelOptimized`, `openModelOptimized` and `initModelOptimizedForce` with the memory bounded: the weights are mapped from a file, not kept in memory. A model of `modelBuilder` too, its encoder mapped. What can't be is refused |
| `openModel("name")`, `openModelOptimized("name")` | The model as `initModel` or `initModelOptimized` opens it, without the tests: only one marked as checked in `AMP/models/checks.json`, which the `init` call does; any other is refused |
| `initModelForce("name")`, `initModelOptimizedForce("name")` | The same with no check at all, nothing read, marked or asked: for a model whose test failed or crashed though you know it is fine |
| `convertModel("name", convert.PTE)`, `convertModel("name", convert.MLPACKAGE, File("out"))` | The model converted by hand to `PT2`, `PTE`, `MLPACKAGE` or `AOTI`, checked; `.file`, `.files`. `initModel(converted.file)` runs an `.mlpackage` or AOTInductor package |
| `serve("name", port = 8765)`, `stopServing("name")` | The model over HTTP |
| `adapter("app", "name")`, `.use("other")`, `.url` | One local URL for whichever model answers now; the model changes while it answers |
| `quietly { }` | The block without the console line each model answer writes, for measuring a model on thousands of texts; the script's own `log` lines still show |
| `ortClosable`, `ortStatic("name")`, `ortRequired("name")`, `ortLimited("name", 3)`, `ortBounded("name", "4 GB")`, `ortAsync` | What a block opens: closed with it, kept across runs, kept while an open model needs it, capped by number, capped by memory, or run in the background. `ortBounded` counts what each model took when it was loaded, its weights at least, and closes the one asked for longest ago; the new one opens first, so for a moment both are there. A function that is one scope is `fun label(text: String) = ortClosable { … }`; everywhere else its value is taken by delegation: `val model by ortStatic("name") { initModel("x") }`, `val label by ortClosable { initModel("x").predict(text) }`. `val m by ortStatic("name").lazy { … }` runs the block at the first use, and takes a value of any type |
| `shell("ls")`, `shellScript(File("x.sh"), args)` | A command in the login shell: `.out`, `.err`, `.exit` |
| `implementation("group:module:version")`, `environment(SettingsEnv("name"))` | A Maven package into the env; the env the script runs in (read before it compiles) |
| `coroutineTemplate("name")`, `template("name")` | A saved template run in the background: `.send`, `.receive`, `.await` |
| `input()`, `output("text")` | The next line of standard input; an answer for whoever started this script |
| `handleBy(handler) { }`, `handleBy(e)`, `errorLog()` | Runs on after an error with the handler's value; what the local text model makes of an error |

**Open at the first use.** An ort block runs at its line; with `.lazy` it runs when its value is first used, and never if nothing uses it:

```kotlin
val sentiment by ortStatic("sentiment").lazy { initModel("sst2") }   // opens nothing yet
println(sentiment.predict("I love this library"))                    // opens it, once, and keeps it
```

It runs once for all threads, and again at the next use if it threw. `ortRequired`, `ortLimited`, `ortBounded` and `ortClosable` have it too; the last closes
what it opened when its block ends, so have that give the answer, not the model. Don't use the value once its scope is freed: the block doesn't
run again. `ortAsync` has none: it starts at once.

## What the logs keep

Each session writes when it was asked and how long it took to a `sessions.log`. A text model, a package and an imported
model can be asked anything and answer anything, so by default neither the text nor the answer is written, only their
length: `(412 characters, not kept)`. An intent model keeps its texts as its manifest says (`keepTexts`), since its
queue and its metrics are made of them. `VEKTOR_LOG_TEXTS` sets it for all of them, `-Dvektor.logTexts` in a program:

| `VEKTOR_LOG_TEXTS` | What is written |
|---|---|
| unset | Texts and answers of intent models that keep them; lengths for everything else |
| `on` | Texts and answers of every model, to look into one |
| `off` | No text of any model |

Lines written before stay as they are; delete a `sessions.log` to be rid of them.

## From Kotlin and Java

The runtime is a library too, one dependency, and it comes with the install: `vektor lib repo` prints the Maven repository
it is in, `~/.local/lib/vektor/repo` after `install.sh`. In a `build.gradle.kts` (Gradle 9, Java 25):

```kotlin
repositories {
    maven(uri(File(System.getProperty("user.home"), ".local/lib/vektor/repo")))
    mavenCentral()
}
dependencies { implementation("org.vektor:vektor-runtime:1.2.0") }
```

A program ships it as any other library: `./gradlew installDist`, `distZip` or a fat jar take its jars along, and the
program runs on a machine with Java 25 and no Vektor on it. The converters are not in those jars: a program that converts
a model needs them there too (`vektor/install.sh --envs`), one that opens a program already converted does not, where
ExecuTorch is in its `modelrt` (an install built on an Apple silicon Mac has it). `vektor lib` prints the folder of the jars
and `vektor lib classpath` all of them joined for `java -cp`, for a program built without Gradle. The jars only the command
uses (its terminal, its logger) are apart, in `lib/cli`. Its entry is the package `vektor`; a model is an
`InteractionModel`, `AutoCloseable`, asked as a script asks it. Import each function you call. In Kotlin:

```kotlin
import vektor.importFromHuggingFace
import vektor.initModel

val name = importFromHuggingFace("Xenova/distilbert-base-uncased-finetuned-sst-2-english", "sst2")
initModel(name).use { println(it.predict("I love this library")) }   // POSITIVE
```

In Java:

```java
import static vektor.vektor.importFromHuggingFace;
import static vektor.vektor.initModel;
import static vektor.vektor.useAmp;

import vektor.InteractionModel;

useAmp(new File("/path/to/AMP"));    // optional, first: the app's AMP folder otherwise
String name = importFromHuggingFace("Xenova/distilbert-base-uncased-finetuned-sst-2-english", "sst2");
try (InteractionModel m = initModel(name)) {       // checked on its first open
    System.out.println(m.predict("I love this library"));     // POSITIVE
    System.out.println(m.scores("This is terrible"));         // {NEGATIVE=0.9997, POSITIVE=0.0003}
}
```

`withInterpreter { ... }` runs a block with every call a `main.kts` has, and closes what it opened when it ends:
`import vektor.withInterpreter`, in Java `import static vektor.vektor.withInterpreter`. The other calls:

| Call | What it does |
|---|---|
| `useAmp(File)` | The AMP folder, before anything else (one per process) |
| `amp()` | The AMP folder in use |
| `initModel(name)`, `initModelOptimized(name)` | A model of AMP/models, or a model file as a `File`; the second on ExecuTorch. Checked on the first open, and marked |
| `initModelBounded(name)`, `openModelBounded(name)`, `initModelBoundedForce(name)` | On ExecuTorch with its weights mapped from a file, not in memory, or a model of `modelBuilder` with its encoder mapped; refused when they can't be |
| `modelBuilder`, `readFile`, `dataset`, `fineTune`, `serve`, `template`, `shell`, ... | Every other call a script has, each imported by its name, `import vektor.modelBuilder`, and called bare. Only a script's console (`log`, `input`) and its env (`import`, `implementation`) stay with scripts |
| `openModel(name)`, `openModelOptimized(name)` | The same without the tests: only what is marked as checked, else a `ModelNotCheckedException` |
| `initModelForce(name)`, `initModelOptimizedForce(name)` | The same with no check at all |
| `importFromHuggingFace(repo, name)` | A Hub repo into AMP/models (its default files), nothing downloaded when it is there; the name to open |
| `importFromHuggingFace(File("models.json"))` | The models the file lists, `{"models": [{"repo": "owner/name", "name": "mine"}, "owner/other"]}`; their names, in its order. A `repo` may be the address of one file. Those that can't be had are named in the exception, once the rest are in |
| `ortStatic`, `ortClosable`, `ortRequired`, `ortLimited`, `ortBounded`, `ortAsync` | How long what a block opens stays open. Import each by its name, `import vektor.ortScopes.ortStatic`, in Java `import static vektor.ortScopes.ortStatic`, and call it bare |
| `ortScopes.print()`, `ortScopes.free(name)`, `ortScopes.freeAll()` | What those blocks keep, a line each; closes what one holds, or all of them: `import vektor.ortScopes` |
| `sessions()` | What is open in this process, a line each |
| `terminate(what)` | Closes the model of that name (`"sst2"`), a session by its `#id`, or every one with `"all"`. A model that is answering isn't cut off: it stays open and `terminate` throws an `IllegalStateException`. Asking a model that was terminated throws one too |

`run(...)` takes and gives ONNX Runtime's own `OnnxTensor`, whatever runtime the model is on: `tensorOf(values, 1, 512)` makes one,
`.shape`, `.floats()` and `.longs()` read it (from the package `vektor`; in Java the functions of `vektor.Tensors`).

ExecuTorch needs `--enable-native-access=ALL-UNNAMED` on the `java` command line.

## Commands

Every command prints its help with `--help`. `-e`, `--amp` and `-v` go before the command.

### model

```
./vektor model list                                 every model: intent, text, speech, imported
./vektor model build data.csv --name intents        trains an intent model on the labeled rows (modelBuilder) and prints its validation
./vektor model build data.csv --test test.csv       validated on the test file instead of a split
./vektor model validate intents                     the last stored validation: accuracy, macro F1, each label
./vektor model metric intents                       its metrics.json as stored, one entry per build (--last the latest, --file its path)
./vektor model serve intents --port 8765            serves it over HTTP until Ctrl-C; POST {"text": "hi"} at /models/intents/predict
./vektor model info intents                         labels, encoder, version, how it was trained, its groups, its serving address
./vektor model graph resnet-18                      its ONNX graph in the browser, as onnx view shows it
./vektor model remove intents                       removes the model's folder, whatever its kind; a session of it is closed first
```

An option a command doesn't know is refused with exit code 2, before anything is done. What follows the name in
`vektor run`, `template run` and `project run` belongs to the script, options too. Elsewhere a word that looks like an
option goes after `--`.

### group

```
./vektor group list                                 every group of every env, and the graphs onnx merge made
./vektor group graph both                           opens the merged graph in the browser; of a group, one of its models' graphs
./vektor group info both                            what the merged graph's record says: its models, their files and SHA-256, their inputs and outputs
./vektor group json both right                      the record itself, or one model's part of it, with empty debugParams and checkRules where it has none
./vektor group json both --edit                      opens it in $VISUAL or $EDITOR, else nano, with those keys put in, and says what can't be read
./vektor group check both                           the files are the ones merged, each model is as its Hugging Face repo has it and no fine-tune, and
                                                  the merged graph answers as its models do; then your own checkRules; --offline, --allow-finetuned
./vektor group debug --on both --paramsFrom one     runs it model by model on the set "one" of its record's debugParams: what goes in, what
                                                  comes out, over each wire; without --paramsFrom, every set
./vektor group import ~/both.onnx --name pair       a graph merged elsewhere, brought into the models with its record
./vektor group rename both pair                     another name for a merged graph
./vektor group remove both                          deletes a merged graph from the models; those it was made from stay
./vektor group add weather intents places           makes the group, or adds the models; --env prod for another env
./vektor group remove weather places                takes a model out; without a model, removes the group
./vektor group open weather "is it raining"         asks the group: each model's answer, then the vote; without texts, every line of standard input
```

Each model in a merged graph's record (`both.json`; `group json both` shows it, `--edit` opens it) has two keys for you to fill in:

```json
"right": {
    "debugParams": { "one": [[3, 0, 2.5]], "two": { "features": [0, 1, 0] } },
    "checkRules": { "a probability": { "output": "scores", "min": 0, "max": 1, "sum": 1 },
                    "the second wins": { "params": "one", "argmax": 1 } }
}
```

- `debugParams`: a set by its name, as a list with a value for each input in the record's order (`null` leaves one out) or an object by
  their names. A value is numbers, nested or flat, or a picture's path. What isn't given comes over its wire, else it is made up; `[]` makes up all.
  A matrix is a row after the other, `"one": [[[1, 2, 3, 4], [5, 6, 7, 8]]]`. A model that takes one row, `float[1, 4]`, is run on each, and the rows are shown under each other.
- `type`, as `float[1, 3]`, is what the model's ONNX file declares, written down when it was merged. Nothing reads it back: ONNX Runtime holds a model to its own file.
- `checkRules`: `output` (not needed when there is one), `params` (the set to run on, else made-up input), and what must hold: `min`, `max`, `sum` and
  `argmax` along the last size, `shape`, `equals`; `tolerance` is 0.001 unless given. A broken rule fails `group check` with exit code 1.

Both stay when the graph is merged again with `--overwrite`, renamed or imported.

A script or a program debugs one too, `import vektor.debug`:

```kotlin
val seen = debug(params = "one", groupedGraph = "dummy-chain")
println(seen)                              // what group debug prints
check(seen.passed) { seen.problems }
seen["left"].gave.getValue("features").floats()
```

The files are first held against the SHA-256 in the record, and looked for among the models by it when they moved. One that changed is an
`IllegalStateException`; merging again with `--overwrite` writes a new record.

### package

```
./vektor package list                               the jars of AMP/pluginDir, and the env's Maven packages
./vektor package search google                     the jars of the GitHub repositories in AMP/github.json with google in the name
./vektor package search --repo owner/name           one repository's jars; no query lists them all
./vektor package add ~/build/greeter.jar            checks the jar has a package class and copies it in; initModel("greeter.jar") opens it
./vektor package add spotify.jar                    a name that is no file is downloaded from those repositories, checked and kept
./vektor package maven org.jsoup:jsoup:1.17.2       adds the Maven package to the env, from Maven Central
./vektor package test greeter.jar                   runs the tests the jar declares (META-INF/vektor/package.json), else one call with hello
./vektor package info greeter.jar                   its metadata, where it came from, whether it opens here, its last test run
./vektor package config                             every jar's config files and whether each is filled in
./vektor package config spotify.jar                 its keys and values, a secret hidden, under the hint above each
./vektor package config spotify.jar clientId=abc    sets a key in the file that has it; a key the file lacks is refused
./vektor package config google-calendar.jar clientId=… clientSecret=… --all-jars   the same keys for every Google package
./vektor package config gmail-reader.jar --file service-account.json --from ~/Downloads/key.json   copies a file in
./vektor package config spotify.jar --edit          opens its files in $VISUAL or $EDITOR, else nano
./vektor package setup google-drive.jar             asks for each key at the terminal; Enter keeps a value
```

`search` matches every word of the query against a jar's name, and its description once the jar is in
`AMP/pluginDir`; a jar already there shows as Added with its version. `info` shows labelled rows: where the jar was
found and came from, its Java and class, each config file and whether it is filled in, its tests, flags and notes,
and last whether it opens here. In a terminal a required file still to fill in is red, an optional one yellow, and
a jar that opens green.

A jar's settings live in `AMP/pluginDir/config/<jar>/`, written from its templates. `config` and `setup` change them
without finding the folder:

- **setup** goes through each file: the hint lines above a key, then the key with its value in brackets. Enter keeps
  it, `-` empties it, and a secret is typed hidden. When another jar already has the same file filled in, as the
  Google packages share `google.properties`, it offers those values first. When the hints name the jar's own
  `authorize` step, it offers to run it, which opens the browser and writes the refresh token.
- **config** sets keys from a script or a shell, each in the file that has a line for it, keeping every comment and
  line around it. `--all-jars` sets them for every other jar with a file of that name. A file that gets a secret is
  made readable by its owner only.
- Environment variables a jar reads, such as `GOOGLE_TRANSLATE_API_KEY`, are shown but set in the shell.

#### Writing a package: run and close

A package is a jar with one public class that fulfils the `VektorPackage` interface:

```kotlin
interface VektorPackage : AutoCloseable {
    fun run(input: String): List<String>   // one text in, the lines to show out
    override fun close()                   // called once, when the host is done with the package
}
```

Implementing it is the easiest way, but any class with the same two methods qualifies, inherited ones included, so a
jar needs no Vektor library to compile against. Both methods are required: the website's upload check and the
samging/jar-jar workflow refuse a jar without them.

| Member | Needed | What Vektor does with it |
|---|---|---|
| A public no-arg constructor | yes | Every `initModel("x.jar")` makes a new instance, in a class loader of its own |
| `configure(File dir)` | no | Called right after the constructor with the jar's config folder, `AMP/pluginDir/config/<jar>/`. `Path`, `String` and `Map<String, String>` work too |
| `List<String> run(String text)` | yes | `.run(text)` and `.answer(text)` call it. Each element is one line |
| `void close()` | yes | Called once, by `.close()`, `:terminate` or the end of a scope. It should release what `run` opened; the class loader is dropped after it |

Vektor's own loader is more lenient than the contract: it also opens a class whose `run` returns something else, or
that has no `close()`. Such a jar works on your machine but cannot be uploaded or added to samging/jar-jar.

```java
package com.example.greeter;

import java.util.List;

public class Greeter {
    public List<String> run(String text) {
        return List.of("Hello to you");
    }

    public void close() {}
}
```

- **Each session is its own bottle.** Two sessions of the same jar never share an instance or a static field, since
  each has its own class loader.
- **`run` runs on a thread of Vektor's**, `vektor-package-call`, with the jar's class loader as the context class loader,
  while the script waits for the answer. Ctrl-C interrupts that thread, so a long `run` should end when it is
  interrupted. An exception thrown by `run` becomes the script's error.
- **Which class is the package class.** The `entry` the jar's metadata names, else the manifest's `Main-Class`, else
  a class implementing an interface named `VektorPackage`, else the first class that fits. A jar with several
  candidates should name one as `entry`.
- **Java.** Vektor runs Java 25, so the classes must be compiled for 25 or older. Vektor's own Kotlin standard library
  is under every package, so a Kotlin package does not need to bundle one.
- **Metadata.** `META-INF/vektor/package.json` gives the name, description, `entry`, `java`, the config files with their
  templates, and the tests `vektor package test` runs. A jar without it still opens. See
  [What a jar needs](../docs/sandbox-scripting.md#what-a-jar-needs-metadata-configuration-and-test-runs).

#### Packages from GitHub

**Requesting a jar.** A script names a GitHub source with `github:`. Vektor downloads the jar, checks it as `package add`
does, and keeps it in `AMP/pluginDir` with `<jar>.source.json` beside it, which records the repository, the file's
sha and its page.

```kotlin
val notes = initModel("github:samging/jar-jar/memory.jar")     // the default branch
val pinned = initModel("github:samging/jar-jar/memory.jar@main")  // a branch, tag or commit
val files = initModel("files.jar")                              // found through AMP/github.json
```

- **Where a plain name is looked for.** The env, then `AMP/pluginDir`, then a path, and last the repositories listed
  in `AMP/github.json`. That file is written on first use with `samging/jar-jar`. Nothing else is asked: the runtime
  runs locally, with no accounts, server or database.
- **Folders and releases.** `github:owner/repo/libs/x.jar` names a folder. A name that is not a file of the repository
  is looked for among the assets of its latest release, or of the release the `@ref` tags. A github.com file address
  works too.
- **Updates.** A `github:` open asks GitHub for the file's sha and downloads only when it changed. When GitHub cannot
  be reached, the copy already there is used. A plain name finds the copy in `AMP/pluginDir` first and does not ask
  GitHub, so open it once with `github:` to take a newer version.
- **Private repositories need a token.** Set `GITHUB_TOKEN`, or `"token"` in `AMP/github.json`. Without one, a private
  repository answers as if it were empty, and the jar is reported as not found. A token also raises GitHub's limit
  of 60 requests an hour.

**Uploading a jar.** samging/jar-jar takes jars through pull requests:

1. Build the jar. In samging/amie-packages, `./gradlew jars` puts every package in `build/jars`.
2. Check it here first: `vektor package add <jar>` runs the same check as a download, and `vektor package test <jar>`
   runs its declared tests.
3. Open a pull request that adds or replaces the jar at the top of samging/jar-jar. A jar in a folder works, but only
   a `github:` source with the folder finds it.
4. The **Check jars** workflow runs two steps over every jar of the repository. The first is the check Vektor makes
   before it keeps a download, and it runs no code of the jar. The second opens each jar as `vektor package test`
   does: it makes the package class with a config folder, calls `configure()`, sends every declared test through
   `run()`, checks the answers and calls `close()`. Each jar gets a JVM of its own and a time limit. A class without
   `List<String> run(String)` and `close()` fails the first step; missing metadata is only a note. The tests run on Linux without keys, so declare ones that
   answer without them, such as `help`.
5. Merge when the check passes. From then on `initModel("<jar>")` finds it on any machine that can read the repository.

### adapter

One local URL for whichever model answers now. The application keeps calling it while the model behind it changes.

```
./vektor adapter serve app resnet-18               answers POST at http://127.0.0.1:8770/adapters/app/predict until Ctrl-C
./vektor adapter use app greetings                 from another terminal: another model answers from now on
./vektor adapter use app resnet-18 --keep          the same, the model before kept in memory to go back to at once
./vektor adapter use app --field review=text       the same address reads your "review" as the text from now on
./vektor adapter use app                           picks the model from a list
./vektor adapter list                              the adapters, their models, and which are answering
```

```
curl --data-binary @cat.jpg http://127.0.0.1:8770/adapters/app/predict
{"adapter":"app","model":"resnet-18","answer":"tabby","predictions":[{"label":"tabby","score":0.47},...],"outputs":{},"ms":21}
```

- **What a request holds**: `{"text": "..."}`, `{"image": "<base64>"}`, `{"audio": "<base64>"}`, `{"inputs": {"name": [[...]]}}`, or a
  file's bytes. It may hold several: each model gets what it takes, encoded as it wants it (tokens, a photo in its size, a
  spectrogram, a tensor of its shape and type). `--field review=text` names what the application calls it.
- **What it answers**: always `model`, `answer`, `predictions` and `outputs`. A classifier fills the first three, a text model `answer`, and
  a model that is neither (a detector, an embedder) `outputs`, its tensors. What the model can't take is a 422 that says what it does.
- **Changing the model**: the new one is opened beside the old, which finishes the requests it has and is then closed. No request
  waits or is refused. One that doesn't open changes nothing. Both are in memory for that moment.
  `--field` changes the same way, and `adapter serve app` again changes the one that runs. Its port, host, path and key need a stop.
- `PUT <url without /predict>/model` with `{"model": "name", "keep": true, "fields": {"review": "text"}}` (or only one of model and fields) changes it over HTTP, and `GET` there says what answers.
- `--path /models/greetings` answers at the address a `serve` had. `--optim` runs the model on ExecuTorch when it can.
- It answers this machine only. `--host` with another address needs `--key '$ENV:NAME'`, sent as `Authorization: Bearer <key>`.

In a script: `val a = adapter("app", "resnet-18"); a.use("greetings"); a.use(model)`, the last with a model the script has open.

### served

```
./vektor served                                    what answers now: models served, adapters with the model behind each, graphs, with their URLs
./vektor served graph app                          the ONNX graph of the model behind the adapter or served model app
./vektor served stop app                           stops it, whichever terminal it was started in; all stops everything
```

- **What it lists**: every Vektor process of this AMP folder is asked (an `vektor run`, a prompt, a program through the library), as `session list`
  does. Saved adapters that aren't running come last. An address that needs a key says so; the key itself is never shown.
- **Several with one name**: `served stop adapter:app` or `model:app` says which, and `<pid>:app` when two processes have it.
- A process that was only serving ends with the last thing stopped in it. A prompt or a program goes on.
- At the prompt: `:served`, `:served stop app`, and `:graph resnet-18`. There `adapter serve`, `model serve` and `onnx view` give the prompt back at once and
  go on until Vektor is left.

### onnx

```
./vektor onnx view model.onnx                      the graph in the browser, drawn by Netron from this machine (Ctrl-C ends it)
./vektor onnx view resnet-18                       the same by a model's name in AMP; one with several graphs asks which
./vektor onnx merge a.onnx b.onnx -o both.onnx     one graph of both, the outputs of a into the inputs of b they fit
./vektor onnx merge a.onnx b.onnx -o both.onnx --parallel   side by side, each with its own inputs and outputs
```

`view` fetches Netron once (a pinned version, its SHA-256 checked) and serves it on localhost only; the model never leaves the
machine. `merge` first runs each model, then the merged one, through `initModelOptimized`, and writes nothing when one can't run on
ExecuTorch (an 8-bit one, which `initModelOptimized` leaves on ONNX Runtime, must run there). Beside the model it writes `both.json`, which holds each merged model under a key of its own, with its
file, inputs, outputs and nodes. The result is put into the models as well, as AMP/models/onnx/both (`both-2` when there is a `both` already), so
`model list` has it and `initModel("both")` opens it.

### env

```
./vektor env list                                   every env with its packages and groups
./vektor env new prod                               an empty env, AMP/env/prod
./vektor env use prod                               main.kts runs in it from now on (its environment line rewritten, or a main.kts made with one)
./vektor env show prod                              its packages, where each came from, its groups
```

### template

```
./vektor template list                              the starter templates and the scripts saved as templates
./vektor template show "Build a model"              its code
./vektor template run "Build a model"               runs it as main.kts
./vektor template export talk --out ~/bundles/talk  a bundle that runs on its own: java -jar run.jar
./vektor template export talk --out ~/b --no-jars   the same without the env's Maven jars and package jars; require.txt lists what to put where
./vektor template new reader [--project house]      a new template, opened in $VISUAL or $EDITOR, else nano; --project puts it at the end of house
./vektor template save --name reader --path ~/reader.kts   keeps the file as the template "reader" (a name taken is saved again); -n and -p for short
./vektor template edit reader                       opens it in $VISUAL or $EDITOR, else nano
./vektor template delete reader                     removes it
```

### session

```
./vektor session list                               the sessions open in this process (:session at the prompt lists the prompt's)
./vektor session runs                               the recorded runs of main.kts
./vektor session terminate "#3"                     closes a session; terminate all closes every one
```

### hf

```
./vektor hf search "sentiment" --format onnx         models of the Hub with an ONNX file, the most downloaded first
./vektor hf search whisper --task asr --limit 5      narrowed to a task: text-classification, ner, tts, asr, embeddings, ...
./vektor hf search qwen --size 100M-1B              by parameters (1B: up to it, 1B-: from it), as the Hub counts them
./vektor hf info onnx-community/whisper-tiny.en      its files that run here, the one import takes, its labels
./vektor hf import onnx-community/whisper-tiny.en --model-name whisper-tiny
                                                   downloads it into AMP/models/<type>; several files that run here are
                                                   picked with the arrow keys, the one taken marked (a pair: its encoders and
                                                   decoders, space takes or leaves one); --take 3 picks for a pipe or a
                                                   script; initModel("whisper-tiny") opens it
```

TensorFlow repos are found under the Hub's `tf-keras` tag (a SavedModel), since `tf` mostly means Keras weights that
don't run here. A gated repo needs `HF_TOKEN` in the environment. A repo with `genai_config.json` beside its ONNX file is an ONNX
Runtime GenAI chat model: it lands in `AMP/models/text/<name>`, where `initModel("<name>")` answers with it.

### run

```
./vektor run train.kts                               the same as ./vektor train.kts
./vektor run "Ask the dummy model"                   a starter or a template by its title
./vektor run house                                   a project: its templates in order in its env, then its main.kts
```

### new

```
./vektor new house                                   a project: AMP/projects/house, a group of templates, in an env named house
./vektor new house reader notifier                   the same, with those templates in it
```

### project

```
./vektor project list                                every project, with its templates
./vektor project show house                          its templates in their order, its env and folder
./vektor project add house speaker [--at 1]          puts a template at the end, or at place 1, moving one already in it
./vektor project remove house notifier               takes it out of the project; the template stays
./vektor project run house                           the same as ./vektor run house
./vektor project edit house                          templates.txt, the order they run in, in $VISUAL or $EDITOR, else nano
```

A project groups templates: `AMP/projects/<name>/templates.txt` holds their ids, one a line, in the order `vektor run`
runs them, each in the project's env; the project's `main.kts` runs after them when it holds more than the line
`vektor new` writes. A run stops at the first template that fails.

### example

```
./vektor example                                    the starters by group: what vektor can do, each ready to run
./vektor example "Ask the dummy model"              prints one
./vektor run "Ask the dummy model"                   runs it
```

The starters are the scripts the app's Examples menu holds. The first `example`, `template` or `run` by title seeds
them into `AMP/templates` as the app does (tagged `starter` and with their group), with what they run on beside them:
a model called `dummy` and `sample-intents.csv`.

## Tests

`./gradlew :vektor:test` runs them against `build/test-amp`, never your AMP folder: the command line, the prompt's
reading of lines and blocks, one script through the interpreter.

## How it is made

Vektor is a module of this repository, `vektor`. The script engine, the models, the groups, the packages,
the envs, the templates, the Hub imports and the model server live in the engine module it depends on
(`runtime`), reached through one facade there, `HeadlessVektor`: the script runtime for a program with no
window. Nothing of the app's window is on its class path: it holds the Kotlin scripting host and compiler, coroutines
and serialization, ONNX Runtime, DJL's tokenizers and engines,
JLine and slf4j-simple. Sources are under `src/main/kotlin/org/vektor/cli`:

| File | What it holds |
|---|---|
| `Main.kt` | The entry point and the exit codes |
| `CommandLine.kt` | What the command line asks for, and a command's flags |
| `Home.kt`, `HomePages.kt`, `HomeScreen.kt`, `Frame.kt`, `Keys.kt` | The interface: what the keys do, its pages, the terminal while it is up, a screen drawn, keys and mouse read |
| `Repl.kt` | The prompt: lines and blocks, its colon commands, JLine's editing and history |
| `ScriptRun.kt` | A script as `main.kts`, the wait for a model left serving |
| `Commands.kt`, `ModelCommands.kt` | The commands |
| `Output.kt`, `Style.kt`, `AmpFolder.kt`, `Banner.kt` | The console on standard output, its colors, the AMP folder, the greeting |
| `jdk.sh`, `install.sh` | The JDK 25 lookup, spliced into the built `bin/vektor` and sourced by the launcher; the install onto the PATH |
