# Image models, 2026-12-25 (macOS arm64, 16 GB)

100 ONNX image models from Hugging Face through `initModel` (ONNX Runtime) and `initModelOptimized` (ExecuTorch), each given
the same four photos, then deleted: classification, detection, segmentation, depth and embeddings. A run was stopped at 6 GB of RAM
or under 3 GB of free disk.

| | |
|---|---|
| open and answer with `initModel` | 100 of 100 |
| ran on ExecuTorch in at least one file | 94 of 100 |
| of those, shown in full precision | 56 |
| peak memory, median and highest | 2.2 GB, 6.6 GB |

`results.tsv` has a row a model: the last run of a file counts, and the first file that ran on ExecuTorch, the default (often
8-bit) one before the full one. `models.tsv` is the list, `runners/` the scripts; `scratch/` stands for the scratch folder.

## 56 more, 2026-12-27

49 open and answer with `initModel`, 36 of them on ExecuTorch too. Together: 149 of 156, 130 on ExecuTorch.

- Found and fixed: a model that takes a photo's bytes (uint8) was refused by the opening check, and took no photo or tensor. 8 of this kind.
- Not opened as a photo's model: a file for TensorRT only, parts of a larger model (features, not a photo, go in), two inputs only their
  own program fills, and models of 1 or 2 channels in a shape of their own (they open, and `run(...)` takes their tensors).

## Speed

ExecuTorch (XNNPACK) against ONNX Runtime on the same photo, measured while other tests ran, so only large differences mean something:

| File | Models | Median | Range | Faster on ExecuTorch |
|---|---|---|---|---|
| 8-bit | 45 | 33 times as long | 4 to 290 times | 0 |
| full precision | 49 | 1.5 times as long | 0.4 to 13 times | 8 |

8-bit integer operators run on ExecuTorch's reference kernels. So `initModelOptimized` leaves a model that computes in 8-bit
integers on ONNX Runtime, without converting it; the 8-bit rows of `results.tsv` were measured before that rule.

## Not on ExecuTorch

| Model | Why |
|---|---|
| `kurnie/yolorealtime` | NonMaxSuppression: its output size depends on the values, which `torch.export` can't trace |
| `Xenova/gelan-c_all` | NonMaxSuppression, the same |
| `PramaLLC/BEN2` | converts and answers right by hand (its mask is off by 0.004 at most on a photo), but `initModelOptimized` checks it beside ONNX Runtime, and the two pass 6 GB |
| `ZhengPeng7/BiRefNet-V2_lite-DIS5K` | its default file uses ONNX Runtime's own operators (`com.microsoft`); the full one passes 6 GB |
| `meangrinch/rfdetr-seg-2xlarge-comic-layout` | one mask value is off by 0.009; it also passes 6 GB |
| `onnx-community/metric3d-vit-small` | converts and runs, but is off by 0.000336 where 0.0003 is allowed |

## Fixed on the way

- **Photos**: `inference("photo.jpg")` reads the size, crop, channels, scale, mean and order a model's own files declare; the channel
  count comes from its first convolution (1 grayscale, 3, 4).
- **AOTI4onnx**: Gather, MatMul, Split, Tile, Pad, and Resize to the nearest pixel at any scale, counted in float32 as ONNX Runtime does.
- **amieconv**: weights stored in integers, BatchNorm names, infinite padding, `detach_`, copies that do nothing. Each weight is written once
  (it was twice). The output shapes are read from the trace, not from a run: BEN2's export went from over 6 GB to 2.3 to 3.7 GB.
- **pt2Topte**: tensors of more than 6 dimensions stay off XNNPACK, and so do copies of a tensor that is used itself.
- **modelrt**: the check of detectors matches their boxes, and a near miss is measured against how much ONNX Runtime differs from itself.

## Open

- An embedding model's answer to `inference` is printed as `index:probability`; `run(...)` gives the numbers.
- A detector's answer to a photo describes its outputs; `run(...)` gives the boxes.
- TorchScript models (`DjlModel`) take no photo by its path.
- Two vektor processes that start at once in a new AMP folder race to unpack ONNX Runtime's library.
- Programs converted before keep each weight twice until they are converted again.
- XNNPACK uses 10 threads on this machine (4 fast cores, 6 slow); DeiT-small ran about 20% faster with 6.
