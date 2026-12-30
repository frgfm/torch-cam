# TorchCAM: class activation explorer

TorchCAM explains PyTorch models with spatial activation maps for images (classes, detected boxes, segmentation masks
or VLM tokens) and signed input-token contributions for text decisions. The [Streamlit explorer](https://github.com/frgfm/torch-cam#playground-app) separates image
classifiers, VLMs and decision models into lazily rendered tabs. The deployed demo is on
[HuggingFace Spaces](https://huggingface.co/spaces/frgfm/torch-cam) 🤗

<p align="center">
    <img src="img/example-light.webp#only-light" alt="A border collie photo beside nine CAM heatmap overlays of it: CAM, GradCAM, GradCAMpp, SmoothGradCAMpp, ScoreCAM, SSCAM, ISCAM, XGradCAM and LayerCAM. Every method is strongest over the dog; SSCAM spreads widest." width="70%">
    <img src="img/example-dark.webp#only-dark" alt="A border collie photo beside nine CAM heatmap overlays of it: CAM, GradCAM, GradCAMpp, SmoothGradCAMpp, ScoreCAM, SSCAM, ISCAM, XGradCAM and LayerCAM. Every method is strongest over the dog; SSCAM spreads widest." width="70%">
</p>
<p align="center">
    <em>Source: image from <a href="https://www.woopets.fr/assets/races/000/066/big-portrait/border-collie.jpg">woopets</a> (activation maps created with a pretrained <a href="https://pytorch.org/vision/stable/models.html#torchvision.models.resnet18">Resnet-18</a>)</em>
</p>

This project is meant for:

* ⚡ **exploration**: assess which image regions or input tokens support a classification
* 🐛 **debugging**: compare predicted and expected classes, and save evidence that humans and AI agents can verify
* 👩‍🔬 **research**: quickly implement your own ideas for new CAM methods

## Installation

To try TorchCAM without installing it, open the [demo](https://huggingface.co/spaces/frgfm/torch-cam) or the
[quicktour notebook in Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/quicktour.ipynb).

Otherwise, create and activate a virtual environment, then install TorchCAM. The examples also need torchvision:

```shell
pip install torchcam torchvision
```

Check out the [installation guide](getting-started/installation.md) for more options.

Having issues with gradients, hooks, or layer selection? See the [troubleshooting guide](getting-started/troubleshooting.md).

## Quick start

Run the next three code blocks in order. A CPU is enough. The first run downloads the ResNet-18 weights (about 45 MB).

Get an image and a model:

--8<-- "README.md:quickstart-input"

Compute the class activation map (CAM), a grid that scores how strongly each image region is linked to a class:

--8<-- "README.md:quickstart-cam"

`class_idx` is the index of the class to explain in the model's logits, its raw scores before softmax. `argmax` picks the top prediction. To explain another class, set `class_idx` by name, for example `weights.meta["categories"].index("tabby")`. The call returns one activation map per target layer. See [Advanced usage](getting-started/advanced-usage.md) for batches, custom models and method selection.

![TorchCAM extraction flow from model input and target-layer hooks to a class activation map.](img/cam-extraction-flow.svg)

Display it:

--8<-- "README.md:quickstart-overlay"

![Two views of one LayerCAM result for a Samoyed photo. Left: the raw 7 by 7 map with a color scale from 0 to 1, strongest at row 2, column 2, in the upper left. Right: the map over the photo, with red on the dog's face.](img/heatmap-light.webp#only-light)
![Two views of one LayerCAM result for a Samoyed photo. Left: the raw 7 by 7 map with a color scale from 0 to 1, strongest at row 2, column 2, in the upper left. Right: the map over the photo, with red on the dog's face.](img/heatmap-dark.webp#only-dark)

## How to read a heatmap

--8<-- "README.md:heatmap-guide"

## Text decisions

See [Text decision models](getting-started/text-decisions.md) for input-token attribution, the API contract and
Laya integration. Install the development version from source until the next release.

## CAM zoo

### Activation-based methods
   * CAM from ["Learning Deep Features for Discriminative Localization"](https://arxiv.org/pdf/1512.04150.pdf)
   * Score-CAM from ["Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks"](https://arxiv.org/pdf/1910.01279.pdf)
   * SS-CAM from ["SS-CAM: Smoothed Score-CAM for Sharper Visual Feature Localization"](https://arxiv.org/pdf/2006.14255.pdf)
   * IS-CAM from ["IS-CAM: Integrated Score-CAM for axiomatic-based explanations"](https://arxiv.org/pdf/2010.03023.pdf)

### Gradient-based methods
   * Grad-CAM from ["Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"](https://arxiv.org/pdf/1610.02391.pdf)
   * Grad-CAM++ from ["Grad-CAM++: Improved Visual Explanations for Deep Convolutional Networks"](https://arxiv.org/pdf/1710.11063.pdf)
   * Smooth Grad-CAM++ from ["Smooth Grad-CAM++: An Enhanced Inference Level Visualization Technique for Deep Convolutional Neural Network Models"](https://arxiv.org/pdf/1908.01224.pdf)
   * Eigen-CAM (not in 0.5.0) from ["Eigen-CAM: Class Activation Map using Principal Components"](https://arxiv.org/abs/2008.00299) (class-independent)
   * X-Grad-CAM from ["Axiom-based Grad-CAM: Towards Accurate Visualization and Explanation of CNNs"](https://arxiv.org/pdf/2008.02312.pdf)
   * Layer-CAM from ["LayerCAM: Exploring Hierarchical Class Activation Maps for Localization"](http://mmcheng.net/mftp/Papers/21TIP_LayerCAM.pdf)
   * Finer-CAM from ["Finer-CAM: Spotting the Difference Reveals Finer Details for Visual Explanation"](https://arxiv.org/abs/2501.11309)
   * LeGrad from ["LeGrad: An Explainability Method for Vision Transformers via Feature Formation Sensitivity"](https://arxiv.org/abs/2404.03214)
   * RefineCAM from ["How to Evaluate and Refine your CAM"](https://arxiv.org/abs/2605.14641)

## Next steps

* [Debug one prediction](getting-started/debug-prediction.md) — compare the predicted and expected classes, and save the evidence.
* [Advanced usage](getting-started/advanced-usage.md) — supported model and task boundaries, choosing the target layer, batched inputs, ViT/3D, and picking a method.
* [Troubleshooting](getting-started/troubleshooting.md) — fixes for the `requires grad` error, `NaN`/blank maps, and hook issues.

## Author

TorchCAM is created and maintained by [François-Guillaume (F-G) Fernandez](https://fgfm.dev) ([@frgfm](https://github.com/frgfm)).
