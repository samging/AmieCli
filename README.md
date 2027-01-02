An interpreter for Kotlin scripts that train, ask, group, and serve neural network models on your own machine (headless). \
Open models in ONNX, TorchScript, TensorFlow, and GGUF, and convert them to ExecuTorch, CoreML, and AOTInductor.  \
You can import models from Hugging Face.  \
Add your own functionality (backend service) Vektor can use jars (they’re defined with certain interface [jars](www.github.com/samging/jar-jar). 

```bash
>>> vektor package --help # lists the public GitHub jar-jars (runs on workflow)
```

#### Build 

Runs on JDK 25.
`install.sh` searches variables (`VEKTOR_JAVA_HOME`, `JAVA_HOME`, the
Mac's `java_home`, Homebrew, sdkman, `/usr/lib/jvm`).

```bash
./gradlew :vektor:installDist      # the distribution under vektor/build/install/vektor
./gradlew test                   # the tests of the engine and the command line; no model or network needed
./gradlew coverage               # the same, then the coverage report in vektor/build/reports/jacoco and its least allowed
vektor/install.sh                  # builds and installs it: ~/.local/lib/vektor, ~/.local/bin/vektor
bin/vektor --version               # from the checkout: builds when the sources change, then runs
```

`vektor/install.sh --prefix /usr/local, --no-build and --uninstall are the other forms.
```bash
vektor # after successful installation should prompt something like
```
<img width="1756" height="662" alt="gitImg" src="https://github.com/user-attachments/assets/eba3d2c0-9d15-42f0-9058-6af7adf9d311" />

#### If implementing pipelining: 
Intent models are trained on an encoder, which the first one downloads by itself (416 MB, once); `VEKTOR_MODELS_DIR` points
at another copy.

#### Convert a model

```kotlin
val gemma = initModelOptimized(importFromHuggingFace("unsloth/gemma-3-270m-it-GGUF"))  // GGUF to ExecuTorch, once, then opened
gemma.answer("What is the capital of France?")

val coreml = convertModel(File("model.onnx"), convert.MLPACKAGE, output = File("out"))
initModel(coreml.file)
```

From ONNX, `.pt2`, TorchScript `.pt` and GGUF to `PTE`, `PT2`, `MLPACKAGE` and `AOTI`, each checked against its source.
[SmolLM2, Gemma 3 and Qwen3 in every format](https://samging.github.io/Websites/vektor/docs/validModels.html#text-formats),
with sizes and answer times.

#### Documentation

[The documentation online](https://samging.github.io/Websites/vektor/index.html), or on your machine:

```bash
vektor :docs # OR:
```
[vektor/README.md](vektor/README.md) guide: every command line, the prompt, the scripting functions, the
exit codes. `vektor docs` opens the learn book, chapter by chapter from the first line to a model served.



#### Examples

Whole projects in [examples/](examples), each with a README and a `setup.sh` that adds it to the AMP folder.

The commands: `run`, `new`, `example`, `model`, `group`, `package`, `env`, `template`, `project`, `session`, `hf`
(Hugging Face) and `docs`, the learn book. Everything Vektor reads or writes is in the AMP folder: `--amp`, else.
`VEKTOR_AMP_DIR`, else the user's data folder (`~/Library/Application Support/Vektor/AMP` on a Mac).


Under the [Apache License 2.0](LICENSE).
