# TorchCAM Notebooks

Explore these runnable notebooks, hosted in [frgfm/notebooks](https://github.com/frgfm/notebooks/tree/main/torch-cam):

Each notebook includes setup cells that pin a development snapshot with fixes after TorchCAM 0.5.0. Run those cells to use the intended implementation.

| Notebook | Use case | Run |
|:---------|:---------|:----|
| [Quicktour](https://github.com/frgfm/notebooks/blob/main/torch-cam/quicktour.ipynb) | Extract CAMs, create overlays, and fuse multiple layers | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/quicktour.ipynb) |
| [Debug a prediction](https://github.com/frgfm/notebooks/blob/main/torch-cam/debug_prediction.ipynb) | Compare predicted and expected classes and save an evidence bundle | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/debug_prediction.ipynb) |
| [Vision Transformers](https://github.com/frgfm/notebooks/blob/main/torch-cam/vision_transformers.ipynb) | Explain a torchvision ViT with LeGrad and token-based GradCAM | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/vision_transformers.ipynb) |
| [Latency benchmark](https://github.com/frgfm/notebooks/blob/main/torch-cam/latency_benchmark.ipynb) | Measure CAM extraction and end-to-end latency on your hardware | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/latency_benchmark.ipynb) |
| [Performance benchmark](https://github.com/frgfm/notebooks/blob/main/torch-cam/performance_benchmark.ipynb) | Evaluate confidence and deletion/insertion faithfulness with an explicit baseline | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/performance_benchmark.ipynb) |
| [Validation audit](https://github.com/frgfm/notebooks/blob/main/torch-cam/validation_audit.ipynb) | Check a fixed set of failures and successful controls, and save a report | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/validation_audit.ipynb) |
| [Shortcut diagnosis and repair](https://github.com/frgfm/notebooks/blob/main/torch-cam/shortcut_repair.ipynb) | Train a model that relies on a shortcut, then test whether CAM-guided training repairs it | [Colab](https://colab.research.google.com/github/frgfm/notebooks/blob/main/torch-cam/shortcut_repair.ipynb) |
