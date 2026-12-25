# Troubleshooting

The errors below are the ones most frequently reported on the
[issue tracker](https://github.com/frgfm/torch-cam/issues) and in
[discussions](https://github.com/frgfm/torch-cam/discussions). Each entry explains the cause and the fix.

For model compatibility, target-layer selection, or 3D/video inputs, see
[Advanced usage](advanced-usage.md#model-and-task-compatibility).

## `RuntimeError: cannot register a hook on a tensor that doesn't require gradient`

*Also reported as `element 0 of tensors does not require grad and does not have a grad_fn`.*

Gradient-based methods (`GradCAM`, `GradCAMpp`, `SmoothGradCAMpp`, `XGradCAM`, `LayerCAM`) backpropagate
through the model, so the forward pass **must build an autograd graph**. The error is raised when autograd is
disabled during the forward — almost always because it ran inside `torch.no_grad()` or `torch.inference_mode()`
(or because *every* model parameter has `requires_grad=False`).

The [quick-start extraction diagram](../index.md#quick-start) shows this as the dotted backward path:
`no_grad()` prevents that path from reaching the target layer.

!!! failure "Disables autograd — the gradient hook cannot attach"
    ```python
    from torchcam.methods import GradCAM

    with GradCAM(model) as cam_extractor:
        with torch.inference_mode():            # ❌ no graph is built
            out = model(input_tensor)
        cams = cam_extractor(out.squeeze(0).argmax().item(), out)
    ```

!!! success "Let autograd run during the forward"
    ```python
    from torchcam.methods import GradCAM

    with GradCAM(model) as cam_extractor:
        out = model(input_tensor)               # ✅ no no_grad / inference_mode
        cams = cam_extractor(out.squeeze(0).argmax().item(), out)
    ```

If your inference pipeline wraps everything in `torch.no_grad()` / `torch.inference_mode()` for speed, move just
the CAM extraction (the hooked forward + the extractor call) outside that context — the rest of your pipeline can
stay under `no_grad` if you like.

!!! note "`model.eval()` and `torch.no_grad()` are orthogonal"
    `eval()` only switches dropout/batch-norm to inference behavior; it does **not** disable autograd, so it is
    safe — and recommended — for every method. The thing to avoid for gradient-based methods is
    `no_grad()`/`inference_mode()`, *not* `eval()`. You generally want `model.eval()` **and** autograd enabled.

!!! tip "Activation-based methods don't need gradients"
    `CAM`, `ScoreCAM`, `SSCAM` and `ISCAM` do not backpropagate, so you *can* keep their forward pass inside
    `torch.inference_mode()`. Only the gradient-based methods require autograd.

| Method family | Model forward | Extractor call |
| --- | --- | --- |
| Activation-based (`CAM`, `ScoreCAM`, …) | `torch.no_grad()` or `torch.inference_mode()` is fine. | No backward pass. |
| Gradient-based (`GradCAM`, `LayerCAM`, …) | Keep autograd enabled. | Backward runs inside the extractor. |

## `AssertionError: Run a successful model forward before computing CAMs`

TorchCAM 0.5.0 reports this as `Inputs need to be forwarded in the model ...`.

The extractor reads activations through hooks that are only active while it is "open". Run the forward pass
**after** creating the extractor (or inside its `with` block), not before:

```python
with GradCAM(model) as cam_extractor:   # hooks registered here
    out = model(input_tensor)           # forward happens while hooks are live
    cams = cam_extractor(class_idx, out)
```

## The activation map is all `NaN`

TorchCAM guards the normalization denominator with an epsilon, so a *flat* map yields zeros rather than `NaN`.
A `NaN` map therefore almost always means the hooked activations or gradients already contained `NaN`/`Inf`
coming from the model itself.

- Check the output: `assert torch.isfinite(out).all()`.
- Run the CAM forward in `float32` (avoid mixed-precision/`autocast` for this step).
- Try a different `target_layer`, or a more numerically stable method (`GradCAM`, `LayerCAM`) — the higher-order
  terms in `GradCAMpp`/`SmoothGradCAMpp` are more prone to floating-point underflow.

## The heatmap is blank / all zeros

Gradient methods apply a `ReLU` before normalization, so a layer with no positive contribution to the chosen
class produces an empty map. Common causes:

- `class_idx` is not the class the layer responds to — pass the prediction: `out.squeeze(0).argmax().item()`.
- The target layer is too shallow/deep — try `LayerCAM` (keeps pixel-wise positive contributions) or
  [another layer](advanced-usage.md#choosing-the-target-layer).
- The model is untrained or the input is out of distribution.
- With the activation-based `CAM`, a `fc_layer` that doesn't match the chosen `target_layer` (its channel count
  or the head it feeds) yields a meaningless or empty map — let `CAM` resolve `fc_layer` automatically, or pass a
  compatible one (see [Choosing the target layer](advanced-usage.md#choosing-the-target-layer)).

## The CAM changes on every run

The model is in training mode, so dropout / batch-norm add randomness. Switch to eval mode before extracting:

```python
model.eval()
```

## `RuntimeError: Trying to backward through the graph a second time`

This happens when you call the extractor more than once after a single forward pass (e.g. to compare several
classes): the first backward frees the graph. Pass `retain_graph=True` on every call but the last, or re-run the
forward before each call:

```python
with GradCAM(model) as cam_extractor:
    out = model(input_tensor)
    cam_a = cam_extractor(class_a, out, retain_graph=True)
    cam_b = cam_extractor(class_b, out)
```

## Hook lifecycle

Extractors register hooks on `target_layer`. Prefer a context manager so hooks are removed automatically:

```python
with LayerCAM(model) as cam_extractor:
    out = model(input_tensor)
    cams = cam_extractor(class_idx, out)
```

For a long-lived extractor, call `disable_hooks()` during unrelated forward passes and `enable_hooks()` before
the CAM forward. Disabling capture preserves existing captures and does not close the extractor.
Use `reset_hooks()` to clear captured inputs, activations, and gradients while keeping hooks registered;
run a fresh model forward before extracting another CAM.

!!! warning "TorchCAM 0.5.0 can return a stale map"
    The checks below are not in 0.5.0. If a forward pass skips a target layer, activation-based methods can
    silently return the map of the previous input. Call `reset_hooks()` before each forward, or use the
    [Git install](installation.md).

Each enabled model forward discards previous captures. CAM extraction requires a successful forward through
every target layer; a failed forward or a skipped conditional branch raises `AssertionError` instead of reusing
features from an earlier input. Run the full model again through the selected layers to recover.

Caller-hook exceptions invalidate captures too, including failures before `forward` starts or after it returns.
Recursive calls share the outer invocation's captures; an inner return cannot mark a failed outer call complete.
Capture bookkeeping is shared when multiple extractors observe one model and removed when the last closes.

Backward-time model calls, including whole-model checkpoint recomputation, preserve the original captures;
manual hook toggles are unnecessary. Use non-reentrant checkpointing (`use_reentrant=False`) for gradient CAMs.
To extract gradient CAMs after an earlier backward call, retain its graph with `backward(retain_graph=True)`.

`remove_hooks()` permanently closes the extractor and releases its captured tensors, just like leaving its
`with` block. Calling it repeatedly is safe. The `closed` property reports this state, including on FinerCAM
and RefineCAM wrappers. A closed extractor raises `RuntimeError` if you try to enable capture, enter it again,
or compute another CAM; create a new extractor instead. Failed built-in extractor initialization also removes
any hooks it already registered, without removing hooks owned by the caller.

## `AttributeError: '...' object has no attribute 'enable_hooks'` / errors when clearing hooks

This usually means a stale or mismatched install. The current API exposes `enable_hooks()`, `disable_hooks()`,
`remove_hooks()` and `reset_hooks()`, and supports the context-manager form (`with GradCAM(model) as ...:`),
which removes the hooks automatically on exit.

- Upgrade first: `pip install -U torchcam`.
- Prefer the `with` form so hooks are always cleaned up.
- Use **one extractor per model at a time** — instantiating several extractors on the same model stacks hooks.
  Scope them with `with`, or call `remove_hooks()` when done.

## `ImportError: cannot import name '...' from 'torchcam'`

The symbol is newer than your installed version. Check the [installation guide](installation.md) for features that are
not in the stable release: those need the Git install, which requires PyTorch 2.13 or higher. For any other symbol,
upgrade with `pip install -U torchcam`.

## Still stuck?

Open a [discussion](https://github.com/frgfm/torch-cam/discussions) or an
[issue](https://github.com/frgfm/torch-cam/issues) with a minimal snippet **and** the output of:

```python
import torch, torchvision, torchcam
print(torchcam.__version__, torch.__version__, torchvision.__version__)
```
