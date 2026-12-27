# Text and clustering models, 2026-12-26 and 27 (macOS arm64, 16 GB)

217 text models from the Hub, none tried before: imported, opened, asked, run by their tensors, clustered, then deleted.
Python (onnxruntime 1.32, tokenizers 0.23) ran the same files, so an answer that is wrong without an error shows too.

| Status | First run | After the fixes | |
|---|---|---|---|
| OK | 57 | 196 | all as in Python |
| PART | 76 | 5 | runs, but something is missing |
| WRONG | 68 | 0 | runs without an error, and answers wrong |
| FAIL | 16 | 16 | doesn't open, or takes no text |

- 211 of 217 open. On the 200 that take plain text, token ids and output numbers are Python's, every one.
- Every vector, label, masked word, answer to a question and score of a pair is what Python makes of the same numbers.
- Clustering (24 sentences, 4 topics, k-means): 84 models, 68 with purity 0.9 or more.
- Four threads on one session gave the same answers on all 201 that answer text.
- 171 models ran again on a fixed build: every one a fault had hit, and 23 that were right before. The other 46 lines
  are from the first run; the column `run` says which (3: the third run below).

## The third run, 2026-12-27

400 more, none tried before, in the same way (files up to 700 MB):

| Status | Models | |
|---|---|---|
| OK | 333 | all as in Python |
| PART | 22 | runs, but something is missing |
| WRONG | 0 | |
| FAIL | 45 | doesn't open, or takes no text |

- 383 open. No token id and no output number differs from Python's.
- Clustering: 127 models, 106 with purity 0.9 or more.
- Vektor's faults it found, fixed: weights kept in a file of their own name (`weights.data`) were not downloaded; a classifier that
  gives a whole number crashed; a long text was read in parts as long as the model allows, and is now read 384 tokens at a time as
  Python's pipeline does. On 60 questions about long texts, 4 models, that finds 58, where the longest parts found 49.
- The 29 question answering models ran again after that. It gained one and lost two: `camembertav2-base-fquad` (0.80 for a wrong
  word, 0.79 for the right one, in Python too) and a Spanish model asked in English.
- Not Vektor's: no `tokenizer.json` (15), another input than text (15), more inputs than a text (12), another output than the Hub's
  label says (16), rerankers exported without their scores (12). Two are the check's: labels that are numbers, a graph with two outputs.
  One was over the run's 700 MB.

## Where to look

- `results.tsv`: one line a model, every step's outcome. `errors.txt`: what is left, by cause, with the message.
  `errors.tsv`: the same, one a line. `logs/`: what the 16 FAIL models printed in the first run.
- `runners/`: `runner.py WORKERS MODELS.tsv HOW_MANY` (several at once, stops at 6 GB a model or 5 GB of free disk),
  `test.kts` (one model), `ref.py` (the Python check), `report.py` (writes the files above), `merge.py` (a rerun into
  them), `publish.py` (into `ONNX_MODELS.txt` and the site's Valid models). `ref/` is a venv beside them.

## Vektor's faults, all fixed

| Fault | Models |
|---|---|
| An embedding model answered its shape, no vector: `answer(text) { v -> … }` gives it now | 70 |
| A model of one number (reranker) always answered 1.0: softmax of one | 23 |
| Question answering gave token numbers, not the words: `answer(question, about = text)` | 17 |
| An embedding model with `id2label`, or whose export calls hidden states logits, was read as a tagger | 14 |
| The masked word was read at the wrong place | 9 |
| Labels that can hold together got softmax, not sigmoid | 5 |
| Text was not cut to the model's own limit, and writing on ran past it | 3 |
| An empty text ended in the graph's own error | 2 |
| The opening check ran zeros only, and refused a good model | 1 |

The tests are in `runtime/src/test/kotlin/org/example/project/text/TextAnswersTest.kt`.

## Not Vektor's

No `tokenizer.json` in the repo (5: they open, and `tokens = { … }` takes ids); needs more than a text, such as audio,
labels to look for or line numbers (10); an export that takes 16 tokens at most, in Python too (jina-clip-v1); a file
without its mask head (3); a file of another kind than its Hub label (2). `Cohee/jina-embeddings-v2-base-en` clusters
badly (0.42) in Python too.
