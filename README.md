# Vektor

An interpreter for Kotlin scripts that train, ask, group, and serve neural network models on your own machine (headless).

- Open models in ONNX, TorchScript, TensorFlow and GGUF. Convert them to ExecuTorch or CoreML, or compile them for your machine with PyTorch's AOTInductor.
- Import models from Hugging Face.
- Train a text classifier on your own texts, or on sets people share in [VektorData](https://github.com/samging/VektorData).
- Use it from your own Kotlin and Java programs.
- Add your own functions as [package jars](vektor/README.md#package).

Vektor is in beta: things may change before 1.2.0.

#### Install

You need Java 25. Download `vektor-v….zip` from the newest of the [releases](https://github.com/samging/AmieCli/releases), then, on a Mac or Linux:

```bash
unzip vektor-v*.zip
./vektor/bin/vektor
```

On Windows, unpack it and start `vektor\bin\vektor.bat`. It starts with a prompt:

<img width="1756" height="662" alt="The prompt of Vektor" src="https://github.com/user-attachments/assets/eba3d2c0-9d15-42f0-9058-6af7adf9d311" />

To have `vektor` in every folder, [build it](#build) with `vektor/install.sh`.

#### Ask a model

At the prompt, or in a script such as `main.kts` that `vektor main.kts` runs. This downloads a model (65 MB) and asks whether a text is positive:

```kotlin
importFromHuggingFace("Xenova/distilbert-base-uncased-finetuned-sst-2-english", "film")
val film = initModel("film")
log(film.predict("lovely film"))      // POSITIVE
```

#### Train a model

```kotlin
modelBuilder("house-commands", dataset("house-commands"))
log(initModel("house-commands").predict("switch the lamp off"))      // lights
```

`dataset` loads a set of VektorData; `readFile(File("intents.csv"))` in its place reads a file of your own with a text and a label column. The
first training downloads the text encoder that every such model is built on (416 MB, once). `VEKTOR_MODELS_DIR` names a folder that has it already.

#### Many models, and only so much memory

```kotlin
val model by ortBounded("models", "4 GB") { initModel("film") }
```

keeps models open from run to run while they take 4 GB at most, and closes the one asked for longest ago when they take more.
`initModelBounded("name")` opens one big model with its weights in a file instead of in memory.

#### On the GPU

`vektor --gpu` runs ONNX models on the GPU on macOS, Linux and Windows, and text models opened with `initModelOptimized` on a Mac with Apple silicon.

#### Convert a model

```kotlin
val gemma = initModelOptimized(importFromHuggingFace("unsloth/gemma-3-270m-it-GGUF"))  // GGUF to ExecuTorch, once, then opened
gemma.answer("What is the capital of France?")

val coreml = convertModel(File("model.onnx"), convert.MLPACKAGE, output = File("out"))
initModel(coreml.file)
```

The converters are Python packages of up to 3.2 GB. `./vektor/sharedLibrariesImport.sh --envs` of the download installs them, or
`vektor/install.sh --envs` of the source; both need git and [uv](https://docs.astral.sh/uv/).

From ONNX, `.pt2`, TorchScript `.pt` and GGUF, each checked against its source:

- `convert.PTE`: an ExecuTorch program
- `convert.MLPACKAGE`: a CoreML model, on a Mac
- `convert.PT2`: a PyTorch ExportedProgram, the step on the way to the others
- `convert.AOTI`: a `.pt2` package compiled for this machine by [AOTInductor](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_inductor.html), the ahead-of-time compiler of PyTorch's TorchInductor. It runs on LibTorch

[SmolLM2, Gemma 3 and Qwen3 in every format](https://samging.github.io/Websites/vektor/docs/validModels.html#text-formats),
with sizes and answer times.

#### Documentation

- [The documentation online](https://samging.github.io/Websites/vektor/index.html)
- [vektor/README.md](vektor/README.md): every command line, the prompt, the scripting functions, the exit codes
- `vektor docs` opens the learn book, chapter by chapter from the first line to a model served; `:docs` does at the prompt

#### Examples

Whole projects in [examples/](examples), each with a README and a `setup.sh` that adds it to the AMP folder.

The commands: `run`, `new`, `example`, `model`, `group`, `package`, `env`, `template`, `project`, `session`, `hf`
(Hugging Face) and `docs`, the learn book. Everything Vektor reads or writes is in the AMP folder: `--amp`, else
`VEKTOR_AMP_DIR`, else the user's data folder (`~/Library/Application Support/Vektor/AMP` on a Mac).

#### Build

Runs on JDK 25, which `install.sh` looks for (`VEKTOR_JAVA_HOME`, `JAVA_HOME`, the Mac's `java_home`, Homebrew, sdkman,
`/usr/lib/jvm`) and installs when there is none.

```bash
vektor/install.sh                  # builds and installs it: ~/.local/lib/vektor, ~/.local/bin/vektor
bin/vektor --version               # from the checkout: builds when the sources change, then runs
./gradlew :vektor:installDist      # the distribution under vektor/build/install/vektor
./gradlew test                     # the tests of the engine and the command line; no model or network needed
./gradlew coverage                 # the same, then the coverage report in vektor/build/reports/jacoco and its least allowed
```

`vektor/install.sh --prefix /usr/local`, `--no-build` and `--uninstall` are the other forms.

Under the [Apache License 2.0](LICENSE).
