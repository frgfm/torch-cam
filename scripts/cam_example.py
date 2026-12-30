# Copyright (C) 2020-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""
CAM visualization
"""

import argparse
import math
from functools import partial
from io import BytesIO
from urllib.request import Request, urlopen

import torch
from PIL import Image
from torchvision.models import get_model, get_model_weights
from torchvision.models.swin_transformer import SwinTransformer
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.transforms.functional import center_crop, normalize, resize, to_pil_image, to_tensor

from torchcam import methods

METHOD_NAMES = tuple(sorted(name for name, value in vars(methods).items() if isinstance(value, type)))


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return value


def _method_list(value):
    names = [name.strip() for name in value.split(",")]
    if any(name not in METHOD_NAMES for name in names):
        raise argparse.ArgumentTypeError(f"choose CAM methods from {', '.join(METHOD_NAMES)}")
    return names


def vit_reshape_transform(tensor, grid_size):
    patches = tensor[:, 1:, :].reshape(tensor.size(0), grid_size, grid_size, tensor.size(-1))
    return patches.permute(0, 3, 1, 2)


def swin_reshape_transform(tensor):
    return tensor.permute(0, 3, 1, 2)


def resolve_transformer_config(model, target_layer):
    reshape_transform = None
    if isinstance(model, VisionTransformer):
        grid_size = model.image_size // model.patch_size
        target_layer = target_layer or model.encoder.layers[-2].ln_1
        reshape_transform = partial(vit_reshape_transform, grid_size=grid_size)
        native_layers = set(model.conv_proj.modules())
    elif isinstance(model, SwinTransformer):
        target_layer = target_layer or model.features[-1][-1].norm2
        reshape_transform = swin_reshape_transform
        native_layers = {model.features[0][0], model.permute, model.avgpool}
    else:
        return target_layer, reshape_transform
    targets = target_layer if isinstance(target_layer, list) else [target_layer]
    native = [(model.get_submodule(layer) if isinstance(layer, str) else layer) in native_layers for layer in targets]
    if any(native):
        if not all(native):
            raise ValueError("Transformer target layers must share a tensor layout")
        reshape_transform = None
    return target_layer, reshape_transform


def build_extractor(model, method, target_layer=None, input_shape=(3, 224, 224), **kwargs):
    extractor_cls = getattr(methods, method)
    if isinstance(target_layer, str) and "," in target_layer:
        target_layer = [name.strip() for name in target_layer.split(",")]
    if extractor_cls is not methods.LeGrad:
        target_layer, reshape_transform = resolve_transformer_config(model, target_layer)
        kwargs.update(input_shape=input_shape, reshape_transform=reshape_transform)
    return extractor_cls(model, target_layer=target_layer, **kwargs)


def _load_image(img_path):
    if img_path.startswith(("http://", "https://")):
        request = Request(  # noqa: S310
            img_path,
            headers={"User-Agent": "TorchCAM (+https://github.com/frgfm/torch-cam)"},
        )
        with urlopen(request, timeout=5) as response:  # noqa: S310  # nosec B310
            img_path = BytesIO(response.read())
    return Image.open(img_path, mode="r").convert("RGB")


def main(args):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from torchcam.utils import overlay_mask  # noqa: PLC0415

    if args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    device = torch.device(args.device)

    # Pretrained imagenet model
    weights = get_model_weights(args.arch).DEFAULT
    model = get_model(args.arch, weights=None if args.weights == "none" else weights).to(device=device).eval()
    # Freeze the model
    model.requires_grad_(False)

    # Image
    pil_img = _load_image(args.img)
    preprocess = weights.transforms()

    # Preprocess image
    resize_image = partial(resize, interpolation=preprocess.interpolation, antialias=preprocess.antialias)
    if args.full_image:
        # Squash the whole image into the model's square input, so the maps cover all of it.
        height_width = preprocess.crop_size * 2  # crop_size is a one-item list
        squashed = to_tensor(resize_image(pil_img, height_width))
        img_tensor = normalize(squashed, preprocess.mean, preprocess.std).to(device=device)
        # Panels are about 300 pixels wide: overlays at full photo size would need gigabytes of memory.
        model_view = pil_img.copy()
        model_view.thumbnail((1024, 1024))
    else:
        # Retain the model's resize/crop for overlays.
        model_view = center_crop(resize_image(pil_img, preprocess.resize_size), preprocess.crop_size)
        img_tensor = preprocess(to_tensor(pil_img)).to(device=device)
    img_tensor.requires_grad_(True)

    cam_methods = args.method or (
        ["GradCAM"]
        if isinstance(model, (VisionTransformer, SwinTransformer))
        else [
            "CAM",
            "GradCAM",
            "GradCAMpp",
            "SmoothGradCAMpp",
            "ScoreCAM",
            "SSCAM",
            "ISCAM",
            "XGradCAM",
            "LayerCAM",
        ]
    )

    # Homogenize number of elements in each row
    num_cols = math.ceil((len(cam_methods) + 1) / args.rows)
    row_height = 1.5 * model_view.height / model_view.width + 0.3
    _, axes = plt.subplots(
        args.rows, num_cols, figsize=(1.5 * num_cols, row_height * args.rows), squeeze=False, layout="constrained"
    )
    # Display input
    ax = axes.flat[0]
    ax.imshow(model_view)
    ax.set_title("Input", size=8)

    for idx, name in enumerate(cam_methods, 1):
        with build_extractor(model, name, args.target, tuple(img_tensor.shape)) as extractor:
            scores = model(img_tensor.unsqueeze(0))
            class_idx = scores.squeeze(0).argmax().item() if args.class_idx is None else args.class_idx
            class_name = weights.meta["categories"][class_idx]
            description = "class-independent" if name == "EigenCAM" else f"class {class_idx} ({class_name})"
            print(f"{name}: {description}")
            activation_map = extractor.fuse_cams(extractor(class_idx, scores))[0].cpu()
        # Convert it to PIL image
        # The indexing below means first image in batch
        heatmap = to_pil_image(activation_map, mode="F")
        # Plot the result
        result = overlay_mask(model_view, heatmap, alpha=args.alpha)

        ax = axes.flat[idx]

        ax.imshow(result)
        ax.set_title(name, size=8)

    for ax in axes.flat:
        ax.axis("off")

    if args.savefig:
        plt.savefig(args.savefig, dpi=200, bbox_inches="tight", pad_inches=0.1, transparent=True)
    if not args.noblock:
        plt.show()


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Saliency Map comparison",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--arch", type=str, default="resnet18", help="Name of the architecture")
    parser.add_argument("--weights", choices=("default", "none"), default="default", help="Torchvision weights")
    parser.add_argument(
        "--img",
        type=str,
        default="https://www.woopets.fr/assets/races/000/066/big-portrait/border-collie.jpg",
        help="The image to extract CAM from",
    )
    parser.add_argument(
        "--full-image",
        action="store_true",
        help="Squash the whole image instead of cropping it (can change the prediction)",
    )
    parser.add_argument("--class-idx", type=int, default=None, help="Class index to inspect (defaults to prediction)")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Default device to perform computation on",
    )
    parser.add_argument("--savefig", type=str, default=None, help="Path to save figure")
    parser.add_argument("--method", type=_method_list, default=None, help="CAM methods, separated by commas")
    parser.add_argument("--target", type=str, default=None, help="Target layers, separated by commas")
    parser.add_argument("--alpha", type=float, default=0.5, help="Transparency of the heatmap")
    parser.add_argument("--rows", type=positive_int, default=1, help="Number of rows for the layout")
    parser.add_argument(
        "--noblock",
        dest="noblock",
        help="Disables blocking visualization",
        action="store_true",
    )
    return parser


if __name__ == "__main__":
    main(_build_parser().parse_args())
