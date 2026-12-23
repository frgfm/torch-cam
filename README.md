<h1 align="center">
  TorchCAM: class activation explorer
</h1>

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/frgfm/torch-cam/actions/workflows/package.yml">
    <img alt="CI Status" src="https://img.shields.io/github/actions/workflow/status/frgfm/torch-cam/package.yml?branch=main&label=CI&logo=github&style=flat-square">
  </a>
  <a href="https://github.com/astral-sh/ruff">
    <img src="https://img.shields.io/badge/Linter-Ruff-FCC21B?style=flat-square&logo=ruff&logoColor=white" alt="ruff">
  </a>
  <a href="https://github.com/astral-sh/ty">
    <img src="https://img.shields.io/badge/Typecheck-Ty-261230?style=flat-square&logo=astral&logoColor=white" alt="ty">
  </a>
  <a href="https://www.codacy.com/gh/frgfm/torch-cam/dashboard?utm_source=github.com&amp;utm_medium=referral&amp;utm_content=frgfm/torch-cam&amp;utm_campaign=Badge_Grade"><img src="https://app.codacy.com/project/badge/Grade/87eaeec3e15442188f96c36bace5faf4" alt="Codacy code quality grade"/></a>
  <a href="https://codecov.io/gh/frgfm/torch-cam">
    <img src="https://img.shields.io/codecov/c/github/frgfm/torch-cam.svg?logo=codecov&style=flat-square&label=Coverage" alt="Test coverage percentage">
  </a>
</p>
<p align="center">
  <a href="https://pypi.org/project/torchcam/">
    <img src="https://img.shields.io/pypi/v/torchcam.svg?logo=PyPI&logoColor=fff&style=flat-square&label=PyPI" alt="PyPi Version">
  </a>
  <img alt="GitHub release (latest by date)" src="https://img.shields.io/github/v/release/frgfm/torch-cam?label=Release&logo=github">
  <img src="https://img.shields.io/pypi/pyversions/torchcam.svg?logo=Python&label=Python&logoColor=fff&style=flat-square" alt="pyversions">
  <a href="https://github.com/frgfm/torch-cam/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/frgfm/torch-cam.svg?label=License&logoColor=fff&style=flat-square" alt="License">
  </a>
</p>
<p align="center">
  <a href="https://huggingface.co/spaces/frgfm/torch-cam">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue" alt="Huggingface Spaces">
  </a>
  <a href="https://colab.research.google.com/github/frgfm/torch-cam/blob/main/notebooks/quicktour.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab">
  </a>
</p>
<p align="center">
  <a href="https://docs.fgfm.dev/torch-cam">
    <img src="https://img.shields.io/github/actions/workflow/status/frgfm/torch-cam/docs.yml?branch=main&label=Documentation&logo=read-the-docs&logoColor=white&style=flat-square" alt="Documentation Status">
  </a>
</p>

Explain PyTorch decisions: activation maps for image classifiers, detectors, segmenters and VLMs, and token contributions for text classifiers.

Debugging one surprising classifier result? Use the [predicted-versus-expected agent workflow](https://docs.fgfm.dev/torch-cam/getting-started/debug-prediction/), install the [portable skill](https://github.com/frgfm/torch-cam/blob/main/.agents/skills/torchcam-debug-prediction/SKILL.md) in your coding agent with `npx skills add frgfm/torch-cam`, or start from [`llms.txt`](https://docs.fgfm.dev/torch-cam/llms.txt).

<p align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/frgfm/torch-cam/main/docs/docs/img/example-dark.webp">
      <img src="https://raw.githubusercontent.com/frgfm/torch-cam/main/docs/docs/img/example-light.webp" alt="A border collie photo beside nine CAM heatmap overlays of it: CAM, GradCAM, GradCAMpp, SmoothGradCAMpp, ScoreCAM, SSCAM, ISCAM, XGradCAM and LayerCAM. Every method is strongest over the dog; SSCAM spreads widest.">
    </picture>
</p>
<p align="center">
    <em>Source: image from <a href="https://www.woopets.fr/assets/races/000/066/big-portrait/border-collie.jpg">woopets</a> (activation maps created with a pretrained <a href="https://pytorch.org/vision/stable/models.html#torchvision.models.resnet18">Resnet-18</a>)</em>
</p>


## Why TorchCAM

- **13 CAM methods plus VLM token maps**: from CAM and Grad-CAM to class-independent EigenCAM\*, LeGrad, RefineCAM and [TAM](https://docs.fgfm.dev/torch-cam/getting-started/advanced-usage/#token-activation-maps-for-vlms)\*.
- **CNNs and Vision Transformers**: automatic target-layer resolution for CNNs, LeGrad and reshape transforms for ViTs.
- **Beyond classification**: explain [detections, segmentation masks and embeddings](https://docs.fgfm.dev/torch-cam/getting-started/advanced-usage/#understanding-targets-and-the-call-signature) with the same extractors.
- **Text decision models**: fast `TokenAblation`\* measures each token's effect; `TokenIG`\* provides embedding Integrated Gradients with numerical checks. Both return class-specific signed maps, including for Laya's decision architecture.
- **Lean**: fully typed, with only 4 runtime dependencies (PyTorch, NumPy, Pillow, Matplotlib).
- **Measurable**: built-in faithfulness metrics (average drop, increase in confidence, deletion/insertion).
- **Agent-ready**: `explain()` saves a manifest-backed evidence bundle that humans and coding agents can verify.

\* Not in the stable 0.5.0 release: install the [latest version](#latest-version).

## Quick Tour

### Start here

**No install:** try the [demo in your browser](https://huggingface.co/spaces/frgfm/torch-cam), or run the [quicktour notebook in Colab](https://colab.research.google.com/github/frgfm/torch-cam/blob/main/notebooks/quicktour.ipynb).

**On your machine**, with Python 3.11 or higher:

```shell
pip install torchcam torchvision
```

Then run the next three code blocks in order. A CPU is enough. The first run downloads the ResNet-18 weights (about 45 MB).

<!-- --8<-- [start:quickstart-input] -->
```python
from urllib.request import urlretrieve
from torchvision.io import decode_image, read_file
from torchvision.models import get_model, get_model_weights

# Get a model and an image
weights = get_model_weights("resnet18").DEFAULT
model = get_model("resnet18", weights=weights).eval()
preprocess = weights.transforms()
urlretrieve("https://github.com/pytorch/hub/raw/master/images/dog.jpg", "dog.jpg")
img = decode_image(read_file("dog.jpg"))

input_tensor = preprocess(img)
```
<!-- --8<-- [end:quickstart-input] -->

Compute the class activation map (CAM), a grid that scores how strongly each image region is linked to a class:

<!-- --8<-- [start:quickstart-cam] -->
```python hl_lines="3 7"
from torchcam.methods import LayerCAM

with LayerCAM(model) as cam_extractor:
  out = model(input_tensor.unsqueeze(0))
  # Explain the top prediction
  class_idx = out.argmax().item()
  activation_map = cam_extractor(class_idx, out)
```
<!-- --8<-- [end:quickstart-cam] -->

Here `class_idx` is the index of the class to explain in the model's logits, its raw scores before softmax. `argmax` picks the top prediction. To explain another class, set `class_idx` by name, for example `weights.meta["categories"].index("tabby")`. The extractor returns one activation map per target layer.

Show the raw map and overlay it on the image:

<!-- --8<-- [start:quickstart-overlay] -->
```python hl_lines="4 12"
import matplotlib.pyplot as plt
from torchvision.transforms.v2.functional import to_pil_image
from torchvision.transforms.functional import center_crop, resize
from torchcam.utils import overlay_mask

# Use the same spatial transforms as inference, before normalization.
model_image = center_crop(
    resize(img, preprocess.resize_size, interpolation=preprocess.interpolation, antialias=preprocess.antialias),
    preprocess.crop_size,
)
cam = activation_map[0].squeeze(0)
overlay = overlay_mask(to_pil_image(model_image), to_pil_image(cam, mode="F"), alpha=0.5)

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
heatmap = left.imshow(cam.numpy(), cmap="jet", vmin=0, vmax=1)
fig.colorbar(heatmap, ax=left, label="Relative activation")
left.set_title("Raw map")
right.imshow(overlay)
right.set_title("Overlay")
for ax in (left, right):
    ax.axis("off")
fig.savefig("heatmap.png")
plt.show()
```
<!-- --8<-- [end:quickstart-overlay] -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/frgfm/torch-cam/main/docs/docs/img/heatmap-dark.webp">
  <img src="https://raw.githubusercontent.com/frgfm/torch-cam/main/docs/docs/img/heatmap-light.webp" alt="Two views of one LayerCAM result for a Samoyed photo. Left: the raw 7 by 7 map with a color scale from 0 to 1, strongest at row 2, column 2, in the upper left. Right: the map over the photo, with red on the dog's face.">
</picture>

### How to read a heatmap

<!-- --8<-- [start:heatmap-guide] -->
- **Color:** red is strongest and blue is weakest. For color-blind readers or black-and-white print, pass `colormap="viridis"` to `overlay_mask` and `cmap="viridis"` to `imshow`: yellow is strongest and dark purple is weakest.
- **Scale:** each map is scaled on its own from 0 to 1. The values are not probabilities. Do not compare colors between images, classes or methods.
- **Detail:** the raw map is a coarse grid, here 7 by 7, stretched over the image. Its edges are not object outlines.
- **Overlay:** `overlay_mask` squares the values before coloring them, so weak regions look weaker. Read values from the raw map.

You can also read the result as text:

```python
rows, cols = cam.shape
row, col = divmod(cam.argmax().item(), cols)
print(f"{weights.meta['categories'][class_idx]}: {out.softmax(-1)[0, class_idx]:.1%}")
if cam.any():
    print(f"Strongest cell: row {row + 1} of {rows}, column {col + 1} of {cols}, from the top left")
    print(f"Cells above half of the maximum: {(cam > 0.5).float().mean():.0%}")
else:
    print("Blank map: no region stands out")
```

**What a heatmap does not prove:** it shows where a method links the image to a class score. It does not prove that the model is right, that the region caused the decision, or that the model is safe to use. Do not use it alone for a medical or other high-stakes decision.

- **If two methods disagree,** neither is right by default: each measures something different. Check that both use the same class and layer, then [measure how the score changes](https://docs.fgfm.dev/torch-cam/reference/metrics/) when the highlighted regions are masked. Do not just keep the map that looks best.
- **If you doubt a map,** compute it again for the same `class_idx` with an untrained copy of the model (`weights=None`). If both maps look alike, the map says little about [what the model learned](https://arxiv.org/abs/1810.03292).
- **If a map is blank,** it is uninformative. It does not mean that a feature is absent. See [Troubleshooting](https://docs.fgfm.dev/torch-cam/getting-started/troubleshooting/).
<!-- --8<-- [end:heatmap-guide] -->

### Choose a method and layer

A CAM extractor wraps your model with [hooks](https://pytorch.org/tutorials/beginner/former_torchies/nnft_tutorial.html#forward-and-backward-function-hooks), functions that PyTorch calls during the forward and backward passes. You run your model as usual, and the extractor collects what it needs.

- **Method:** replace `LayerCAM` with another method, such as `GradCAM` or `ScoreCAM`. Some methods need more arguments: `LeGrad` and `RefineCAM` need `target_layer`. See [Choosing a CAM method](https://docs.fgfm.dev/torch-cam/getting-started/advanced-usage/#choosing-a-cam-method).
- **Layer:** by default, the map comes from the last non-reduced convolutional layer. Pass `target_layer` to the constructor to use another one.

### Save the evidence

`explain()` runs the model, computes the maps and writes them to a folder with a machine-readable manifest:

```python
from urllib.request import urlretrieve
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import center_crop, resize
from torchcam.explain import explain

urlretrieve("https://github.com/pytorch/hub/raw/master/images/dog.jpg", "dog.jpg")
image = Image.open("dog.jpg").convert("RGB")
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).eval()

preprocess = weights.transforms()
input_tensor = preprocess(image).unsqueeze(0)
model_image = center_crop(
    resize(image, preprocess.resize_size, interpolation=preprocess.interpolation, antialias=preprocess.antialias),
    preprocess.crop_size,
)
result = explain(model, input_tensor, class_names=weights.meta["categories"])
result.save("torchcam-explanation", model_image)  # CAMs, heatmaps, overlays and manifest.json
```

Pass `expected_class_idx` to compare the prediction with the class you expected. See [Debug one prediction](https://docs.fgfm.dev/torch-cam/getting-started/debug-prediction/) for the full contract.

### Explain a text decision

Use your existing classifier and tokenizer; TorchCAM adds no Transformers or Laya dependency.
`TokenAblation` and `TokenIG` are not in 0.5.0: install from source, as shown below.

<!-- --8<-- [start:quickstart-text] -->
```python
from torchcam.methods import TokenAblation

# model and tokenizer are your loaded text classifier and its tokenizer.
inputs = tokenizer("I was charged twice. Please refund the duplicate payment.", return_tensors="pt", return_special_tokens_mask=True)
inputs = {key: value.to(next(model.parameters()).device) for key, value in inputs.items()}
token_mask = inputs["attention_mask"].bool() & ~inputs.pop("special_tokens_mask").bool()
extractor = TokenAblation(model, output_transform=lambda output: output.logits)
result = extractor(inputs, replacement_id=tokenizer.mask_token_id, token_mask=token_mask)

probabilities = result.scores.softmax(-1)  # Use the model's calibration instead when applicable.
contributions = result.attributions      # (batch, classes, input_tokens), signed class-logit changes
```
<!-- --8<-- [end:quickstart-text] -->

Positive effects mean replacing a token lowers that class score; other tokens stay fixed. Effects can interact and
need not add up. Use a replacement ID appropriate to the model, and exclude special/context tokens with `token_mask`.
For additive embedding-path contributions, use `TokenIG`. Token effects are not probabilities; highlight positive
values beside each decision's probability for a simple CAM-style display.
See [Text decision models](https://docs.fgfm.dev/torch-cam/getting-started/text-decisions/) for masks, baselines,
efficiency, the result contract, and Laya integration.

> [!TIP]
> Using your own (non-torchvision) model, a Vision Transformer, 3D/video data, or batched inputs? Read the [**Advanced usage guide**](https://docs.fgfm.dev/torch-cam/getting-started/advanced-usage/) — it also covers how to choose the right `target_layer` and CAM method.
>
> Hitting a `cannot register a hook ...` / `requires grad` error, a `NaN`, or a blank heatmap? See [**Troubleshooting**](https://docs.fgfm.dev/torch-cam/getting-started/troubleshooting/).

## Setup

Python 3.11 or higher and [uv](https://docs.astral.sh/uv/)/[pip](https://pip.pypa.io/en/stable/installation/) are required to install TorchCAM. Both versions below support NumPy 1.26.4 and NumPy 2 (`numpy>=1.26.4,<3`). Use the torchvision release that matches your PyTorch version. PyTorch publishes no Intel Mac wheels for the versions TorchCAM supports.

### Stable release

You can install the last stable release of the package using [pypi](https://pypi.org/project/torchcam/) as follows:

```shell
pip install torchcam
```

Version 0.5.0 requires PyTorch 2.4.1 or higher (`torch>=2.4.1,<3`) and Pillow 9.3 or higher.

### Latest version

Alternatively, if you wish to use the latest features of the project that haven't made their way to a release yet, you can install the package from source:

```shell
pip install "torchcam @ git+https://github.com/frgfm/torch-cam.git"
```

This version requires PyTorch 2.13 or higher (`torch>=2.13,<3`, paired with torchvision 0.28) and Pillow 13 or higher. On macOS, its PyTorch wheels need Apple Silicon and macOS 14 or later.


## CAM Zoo

This project is developed and maintained by [its author](#author), but the implementation was based on the following research papers:

- [Learning Deep Features for Discriminative Localization](https://arxiv.org/abs/1512.04150): the original CAM paper
- [Grad-CAM](https://arxiv.org/abs/1610.02391): GradCAM paper, generalizing CAM to models without global average pooling.
- [Grad-CAM++](https://arxiv.org/abs/1710.11063): improvement of GradCAM++ for more accurate pixel-level contribution to the activation.
- [Smooth Grad-CAM++](https://arxiv.org/abs/1908.01224): SmoothGrad mechanism coupled with GradCAM.
- [Score-CAM](https://arxiv.org/abs/1910.01279): score-weighting of class activation for better interpretability.
- [SS-CAM](https://arxiv.org/abs/2006.14255): SmoothGrad mechanism coupled with Score-CAM.
- [IS-CAM](https://arxiv.org/abs/2010.03023): integration-based variant of Score-CAM.
- [XGrad-CAM](https://arxiv.org/abs/2008.02312): improved version of Grad-CAM in terms of sensitivity and conservation.
- [Layer-CAM](http://mftp.mmcheng.net/Papers/21TIP_LayerCAM.pdf): Grad-CAM alternative leveraging pixel-wise contribution of the gradient to the activation.
- [Finer-CAM](https://arxiv.org/abs/2501.11309): contrastive CAM objective highlighting differences between similar classes.
- [LeGrad](https://arxiv.org/abs/2404.03214): layerwise positive attention-gradient maps for Vision Transformers.
- [RefineCAM](https://arxiv.org/abs/2605.14641): multi-layer refinement producing high-resolution activation maps.

*Not sure which one to use? See [Choosing a CAM method](https://docs.fgfm.dev/torch-cam/getting-started/advanced-usage/#choosing-a-cam-method).*

<p align="center">
    <img src="https://github.com/frgfm/torch-cam/releases/download/v0.2.0/video_example_wallaby.gif" alt="Animated video of a wallaby with a LayerCAM overlay on each frame.">
</p>
<p align="center">
    <em>Source: <a href="https://www.youtube.com/watch?v=hZJN5BzKfxk">YouTube video</a> (activation maps created by <a href="https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.LayerCAM">Layer-CAM</a> with a pretrained <a href="https://pytorch.org/vision/stable/models.html#torchvision.models.resnet18">ResNet-18</a>)</em>
</p>



## What else

### Documentation

The full package documentation is available [here](https://docs.fgfm.dev/torch-cam/) for detailed specifications.

### Playground app

The Streamlit explorer has three tabs, each with a model selector. Models load only when you request an explanation:

- **Image classifiers**: pretrained torchvision models, class probabilities, CAMs and overlays.
- **VLMs**: [BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base), [Qwen3-VL 2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) generate captions. Select a token to view its CAM and next-token probability. See [VLM attribution](https://docs.fgfm.dev/torch-cam/getting-started/advanced-usage/#token-activation-maps-for-vlms) for architecture-specific targets.
- **Decision models**: [Laya](https://huggingface.co/convaiinnovations/laya) and [Decider-0.8B](https://huggingface.co/Mapika/decider-0.8b) score allowed routing choices directly. [MiniLM](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) and [DeBERTa](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0) provide NLI baselines. All use `TokenAblation`, with one probability and input-token heatmap per option; signed effects are downloadable as JSON.

Uploads accept JPEG/PNG and clear on tab changes; other controls persist. The cache retains one model, with serialized
inference per model; active requests can keep an evicted model alive during replacement. A GPU is recommended for the
larger VLMs; Gemma requires CUDA or a BF16-accelerated CPU. The VLM displays its actual processed image beside the map.
Text explanations are limited to 64 ticket tokens. See [text decision models](https://docs.fgfm.dev/torch-cam/getting-started/text-decisions/)
for replacement baselines, native probability calibration and interpretation limits.

Install the optional demo dependencies ([Streamlit](https://streamlit.io/), Transformers and Laya) to run it locally:

```
pip install -e ".[demo]"
```

You can then easily run your app in your default browser by running:

```
streamlit run demo/app.py
```

The first computation downloads the selected pretrained checkpoint; later computations use the local model cache.
For offline verification, `python demo/smoke.py` checks navigation, UI state, input alignment and native model adapters
using small random-weight fixtures. These fixtures are only tests; the app always requests pretrained checkpoints.
`python demo/smoke.py --pretrained` downloads the deployed models, checks routing examples and verifies that masking
high-ranked regions reduces subject-token confidence more than masking low-ranked regions across multiple removal
fractions. Gemma is skipped on CPUs without BF16 acceleration. Trusted deployments run it.
The deployed version is available on [Hugging Face Spaces](https://huggingface.co/spaces/frgfm/torch-cam).

![An earlier version of the TorchCAM demo, showing an input photo, its raw CAM and the overlay side by side, with model and CAM settings in a sidebar.](https://github.com/frgfm/torch-cam/releases/download/v0.2.0/torchcam_demo.png)

### Visualization script

An example script is provided for you to benchmark the heatmaps produced by multiple CAM approaches on the same image:

```shell
python scripts/cam_example.py --arch resnet18 --class-idx 232 --rows 2 --full-image
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/frgfm/torch-cam/main/docs/docs/img/example-dark.webp">
  <img src="https://raw.githubusercontent.com/frgfm/torch-cam/main/docs/docs/img/example-light.webp" alt="A border collie photo beside nine CAM heatmap overlays of it: CAM, GradCAM, GradCAMpp, SmoothGradCAMpp, ScoreCAM, SSCAM, ISCAM, XGradCAM and LayerCAM. Every method is strongest over the dog; SSCAM spreads widest.">
</picture>

*All script arguments can be checked using `python scripts/cam_example.py --help`*

### Performance benchmarks

The purpose of CAM methods is to provide interpretability and they do so by pointing the biggest influence factors on the model outputs. Ideally the CAM should pinpoint all the visual cues that have any influence of the output classification score.
For this, we use two metrics:

- [Increase in Confidence](https://docs.fgfm.dev/torch-cam/reference/metrics/#torchcam.metrics.ClassificationMetric) (higher is better): the fraction of inputs for which masking with the CAM increases the probability of the original predicted class.
- [Average Drop](https://docs.fgfm.dev/torch-cam/reference/metrics/#torchcam.metrics.ClassificationMetric) (lower is better): the mean relative decrease in that class probability after masking, with increases counted as zero drop.

The table below records **historical October 2025 results**, obtained with earlier metric and CAM implementations. These values have not been revalidated with the current implementation. The ResNet-18 LayerCAM row has been corrected to match the recorded CSV and [original benchmark notebook](https://github.com/frgfm/notebooks/blob/556a1f6d00da759e80b544072c01434df910a50d/torch-cam/performance_benchmark.ipynb).

| CAM method | Arch | Average drop (↓) | Increase in confidence (↑) |
| ---------- | ---- | ---------------- | -------------------------- |
| [GradCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.GradCAM) | resnet18 | 0.2686 | 0.2250 |
| [GradCAMpp](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.GradCAMpp) | resnet18 | 0.5271 | 0.1962 |
| [SmoothGradCAMpp](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.SmoothGradCAMpp) | resnet18 | 0.2088 | 0.2499 |
| [LayerCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.LayerCAM) | resnet18 | 0.1805 | 0.2894 |
| [GradCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.GradCAM) | mobilenet_v3_large | 0.2678 | 0.3483 |
| [GradCAMpp](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.GradCAMpp) | mobilenet_v3_large | 0.3182 | 0.2535 |
| [SmoothGradCAMpp](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.SmoothGradCAMpp) | mobilenet_v3_large | 0.2681 | 0.2678 |
| [LayerCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.LayerCAM) | mobilenet_v3_large | 0.2526 | 0.2882 |

The recorded protocol used the validation set of [imagenette2-320](https://github.com/fastai/imagenette), `Resize(256)` followed by `CenterCrop(224)`, and target layers `layer4` for ResNet-18 and `features` for MobileNet V3 Large. It evaluated the original predicted class. Masking multiplies the ImageNet-normalized input by the CAM: a zero mask therefore corresponds to the ImageNet mean RGB color, not black. No original random seed was recorded; stochastic CAMs and changes to CAM or metric numerics require a fresh benchmark run.

You can run a new benchmark on your hardware with an explicit seed and weight version as follows:

```bash
uv run --extra scripts python scripts/eval_perf.py ~/Downloads/imagenette2-320 LayerCAM --arch mobilenet_v3_large --seed 0 --weights IMAGENET1K_V2
```

The optional `--deletion-insertion` evaluation uses a normalized zero baseline for both curves and 20 perturbation steps by default. It generates CAMs separately from the classification metrics, consuming extra random draws that can change subsequent stochastic classification CAMs even with the same seed; compare stochastic methods using the same flags. This differs from the original RISE protocol, which uses a blurred image as its insertion baseline; scores from different protocols are not directly comparable.

*All script arguments can be checked using `python scripts/eval_perf.py --help`*

### Latency benchmark

You crave for beautiful activation maps, but you don't know whether it fits your needs in terms of latency?

The table below preserves **historical October 2021 CPU latency measurements** (initial forward pass not included), from the [original benchmark commit](https://github.com/frgfm/torch-cam/commit/8237aef5756daeb85a49f87293cafef35277c295). They have not been revalidated with current implementations. The GPU column has been retired because the original timer did not synchronize CUDA operations; the current `scripts/eval_latency.py` synchronizes CUDA before and after timing.

| CAM method | Arch | CPU mean (std) |
| ---------- | ---- | -------------- |
| [CAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.CAM) | resnet18           | 0.14ms (0.03ms)      |
| [GradCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.GradCAM) | resnet18           | 40.66ms (1.82ms)     |
| [GradCAMpp](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.GradCAMpp) | resnet18           | 41.61ms (3.24ms)     |
| [SmoothGradCAMpp](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.SmoothGradCAMpp) | resnet18           | 239.27ms (7.85ms)    |
| [ScoreCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.ScoreCAM) | resnet18           | 6796.89ms (415.14ms) |
| [XGradCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.XGradCAM) | resnet18           | 40.63ms (2.03ms)     |
| [LayerCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.LayerCAM) | resnet18           | 40.91ms (1.79ms)     |
| [CAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.CAM) | mobilenet_v3_large | N/A*                 |
| [GradCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.GradCAM) | mobilenet_v3_large | 26.64ms (3.46ms)     |
| [GradCAMpp](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.GradCAMpp) | mobilenet_v3_large | 25.50ms (3.10ms)     |
| [SmoothGradCAMpp](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.SmoothGradCAMpp) | mobilenet_v3_large | 156.25ms (4.89ms)    |
| [ScoreCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.ScoreCAM) | mobilenet_v3_large | 679.16ms (55.04ms)   |
| [XGradCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.XGradCAM) | mobilenet_v3_large | 24.21ms (2.94ms)     |
| [LayerCAM](https://docs.fgfm.dev/torch-cam/reference/methods/#torchcam.methods.LayerCAM) | mobilenet_v3_large | 25.14ms (3.17ms)     |

**The base CAM method cannot work with architectures that have multiple fully-connected layers*

These CPU measurements used 100 iterations on (224, 224) inputs and a laptop with an [Intel(R) Core(TM) i7-10750H](https://ark.intel.com/content/www/us/en/ark/products/201837/intel-core-i710750h-processor-12m-cache-up-to-5-00-ghz.html).

You can run this latency benchmark for any CAM method  on your hardware as follows:

```bash
uv run --extra scripts python scripts/eval_latency.py SmoothGradCAMpp --device cpu --weights none --output latency.json
```

Each command runs five fresh processes with one CPU thread. It reports the first call after extractor setup, then runs 10 full CAM warm-up calls before collecting 100 samples. Use `--repeat`, `--threads`, `--warmup`, and `--it` to change these settings. `--weights none` uses an untrained model and avoids downloads; omit it to use pretrained weights.

The default `--scope extractor` excludes the initial model forward pass. `--scope end-to-end` includes the forward pass and CAM extraction; both exclude image loading, preprocessing, device transfers, and extractor setup. The JSON report saves raw samples, median/p95 latency, resolved layers and weights, versions, revision, and script hash. Summary latency statistics are medians of trial statistics; memory uses the highest peak. Peak RSS is the highest RAM use of a worker through setup and measurement, including output checks. CUDA allocated and reserved memory are reported separately. RSS is unavailable on Windows.

ViT and Swin spatial methods preserve channel-first targets and reshape token/channel-last targets. In `eval_latency.py`, LeGrad needs an explicit transformer block (`--target-layer encoder.layers.encoder_layer_11` for `vit_b_16`), and RefineCAM needs at least two repeated `--target-layer` arguments. `cam_example.py` uses `--target` for both methods: `--target encoder.layers.encoder_layer_11` for LeGrad or `--target layer3,layer4` for RefineCAM. Targets in one extractor must share a tensor layout.

*All script arguments can be checked using `python scripts/eval_latency.py --help`*

### Example notebooks

<!-- --8<-- [start:notebooks] -->
Read each notebook with its results in the documentation, or run it in Colab.

The first four live in this repository and install the current `main` branch. The other three live in [frgfm/notebooks](https://github.com/frgfm/notebooks/tree/main/torch-cam) and pin a TorchCAM commit.

| Notebook | Use case | Run |
|:---------|:---------|:----|
| [Quicktour](https://docs.fgfm.dev/torch-cam/notebooks/quicktour/) | Extract CAMs, create overlays, and fuse multiple layers | [Colab](https://colab.research.google.com/github/frgfm/torch-cam/blob/main/notebooks/quicktour.ipynb) |
| [Debug a prediction](https://docs.fgfm.dev/torch-cam/notebooks/debug_prediction/) | Compare predicted and expected classes and save an evidence bundle | [Colab](https://colab.research.google.com/github/frgfm/torch-cam/blob/main/notebooks/debug_prediction.ipynb) |
| [Vision Transformers](https://docs.fgfm.dev/torch-cam/notebooks/vision_transformers/) | Explain a torchvision ViT with LeGrad and token-based GradCAM | [Colab](https://colab.research.google.com/github/frgfm/torch-cam/blob/main/notebooks/vision_transformers.ipynb) |
| [Performance benchmark](https://docs.fgfm.dev/torch-cam/notebooks/performance_benchmark/) | Evaluate confidence and deletion/insertion faithfulness with an explicit baseline | [Colab](https://colab.research.google.com/github/frgfm/torch-cam/blob/main/notebooks/performance_benchmark.ipynb) |
| [Latency benchmark](https://github.com/frgfm/notebooks/blob/main/torch-cam/latency_benchmark.ipynb) | Measure CAM extraction and end-to-end latency on your hardware | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/latency_benchmark.ipynb) |
| [Validation audit](https://github.com/frgfm/notebooks/blob/main/torch-cam/validation_audit.ipynb) | Check a fixed set of failures and successful controls, and save a report | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/validation_audit.ipynb) |
| [Shortcut diagnosis and repair](https://github.com/frgfm/notebooks/blob/main/torch-cam/shortcut_repair.ipynb) | Train a model that relies on a shortcut, then test whether CAM-guided training repairs it | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/shortcut_repair.ipynb) |
<!-- --8<-- [end:notebooks] -->

## Author

TorchCAM is created and maintained by [François-Guillaume (F-G) Fernandez](https://fgfm.dev) ([@frgfm](https://github.com/frgfm)).

## Citation

If you wish to cite this project, feel free to use this [BibTeX](http://www.bibtex.org/) reference:

```bibtex
@misc{torcham2020,
    title={TorchCAM: class activation explorer},
    author={François-Guillaume Fernandez},
    year={2020},
    month={March},
    publisher = {GitHub},
    howpublished = {\url{https://github.com/frgfm/torch-cam}}
}
```

## Contributing

Feeling like extending the range of possibilities of CAM? Or perhaps submitting a paper implementation? Any sort of contribution is greatly appreciated!

You can find a short guide in [`CONTRIBUTING`](CONTRIBUTING.md) to help grow this project!

## License

Distributed under the Apache 2.0 License. See [`LICENSE`](LICENSE) for more information.

[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Ffrgfm%2Ftorch-cam.svg?type=large&issueType=license)](https://app.fossa.com/projects/git%2Bgithub.com%2Ffrgfm%2Ftorch-cam?ref=badge_large&issueType=license)
