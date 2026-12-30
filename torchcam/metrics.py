# Copyright (C) 2022-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from copy import copy
from typing import Any, Protocol, cast

import torch

from .methods._utils import _model_eval
from .methods.core import OutputTarget, _resolve_targets, _target_scores


class _CAMExtractor(Protocol):
    model: torch.nn.Module

    def __call__(
        self,
        class_idx: int | list[int] | None = None,
        scores: Any = None,
        normalized: bool = True,
        *,
        targets: OutputTarget | list[OutputTarget] | None = None,
        **kwargs: Any,
    ) -> list[torch.Tensor]: ...

    def fuse_cams(self, cams: list[torch.Tensor]) -> torch.Tensor: ...

    def _hooks_off(self) -> AbstractContextManager[None]: ...


@contextmanager
def _adapt_model_output(model: torch.nn.Module, output_fn: Callable[[Any], Any] | None) -> Generator[None, None, None]:
    if output_fn is None:
        yield
        return
    handle = model.register_forward_hook(lambda _module, _args, output: output_fn(output))
    try:
        yield
    finally:
        handle.remove()


def _copy_score_input(output: Any) -> Any:
    """Copy tensor leaves without carrying the CAM's autograd graph into metric scoring."""  # noqa: DOC201
    if isinstance(output, torch.Tensor):
        return output.detach().clone()
    if isinstance(output, dict):
        result = copy(output)
        result.update((key, _copy_score_input(value)) for key, value in output.items())
        return result
    if isinstance(output, list):
        result = copy(output)
        result[:] = [_copy_score_input(value) for value in output]
        return result
    if isinstance(output, tuple):
        values = tuple(_copy_score_input(value) for value in output)
        return type(output)(*values) if hasattr(output, "_fields") else type(output)(values)
    return output


def _get_outputs(
    cam_extractor: _CAMExtractor,
    logits_fn: Callable[[Any], Any] | None,
    input_tensor: torch.Tensor,
) -> tuple[Any, Any]:
    output = cam_extractor.model(input_tensor)
    return output, output if logits_fn is None else logits_fn(_copy_score_input(output))


def _resolve_class_idx(scores: torch.Tensor, class_idx: int | list[int] | None) -> tuple[int | list[int], torch.Tensor]:
    batch_size, num_classes = scores.shape
    if isinstance(class_idx, bool):
        raise TypeError("class_idx must be an integer, a list of integers, or None")
    if class_idx is None:
        target_indices = scores.argmax(dim=-1)
        return target_indices.detach().cpu().tolist(), target_indices

    if isinstance(class_idx, int):
        if class_idx < 0 or class_idx >= num_classes:
            raise ValueError("class_idx is out of range")
        return class_idx, torch.full((batch_size,), class_idx, device=scores.device, dtype=torch.long)

    if not isinstance(class_idx, list) or any(not isinstance(idx, int) or isinstance(idx, bool) for idx in class_idx):
        raise TypeError("class_idx must be an integer, a list of integers, or None")
    if len(class_idx) != batch_size:
        raise ValueError("per-sample class_idx must match the batch size")
    if any(idx < 0 or idx >= num_classes for idx in class_idx):
        raise ValueError("class_idx is out of range")
    return class_idx, torch.tensor(class_idx, device=scores.device)


def _get_cam_and_scores(
    cam_extractor: _CAMExtractor,
    output: Any,
    scores: Any,
    class_idx: int | list[int] | None,
    targets: list[OutputTarget] | None,
    *,
    nonnegative: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    extractor_idx, target_indices = _resolve_class_idx(scores, class_idx) if targets is None else (None, None)
    selected_scores = _validate_scores(_select_scores(scores, target_indices, targets), nonnegative=nonnegative)
    cams = cam_extractor(extractor_idx, output) if targets is None else cam_extractor(scores=output, targets=targets)
    return cam_extractor.fuse_cams(cams), target_indices, selected_scores


def _validate_scores(scores: torch.Tensor, *, nonnegative: bool = False) -> torch.Tensor:
    if not torch.isfinite(scores).all():
        raise ValueError("selected metric scores must be finite")
    if nonnegative and (scores < 0).any():
        raise ValueError(
            "classification confidence scores must be nonnegative; use logits_fn to convert to probabilities"
        )
    scores = scores.detach()
    return scores.float() if scores.dtype in {torch.float16, torch.bfloat16} else scores


def _select_scores(
    scores: Any,
    target_indices: torch.Tensor | None,
    targets: list[OutputTarget] | None,
) -> torch.Tensor:
    if targets is not None:
        return _target_scores(scores, targets)
    return cast(torch.Tensor, scores).gather(1, cast(torch.Tensor, target_indices).unsqueeze(1)).squeeze(1)


def _filter_selection(
    target_indices: torch.Tensor | None,
    targets: list[OutputTarget] | None,
    valid: torch.Tensor,
) -> tuple[torch.Tensor | None, list[OutputTarget] | None]:
    if targets is not None:
        return None, [target for target, keep in zip(targets, valid, strict=True) if keep]
    return cast(torch.Tensor, target_indices)[valid], None


def _resize_cam(cam: torch.Tensor, spatial_shape: tuple[int, ...]) -> torch.Tensor:
    interpolation_mode = {1: "linear", 2: "bilinear", 3: "trilinear"}.get(len(spatial_shape))
    if interpolation_mode is None:
        raise ValueError("only 1D, 2D, and 3D spatial inputs are supported")
    return torch.nn.functional.interpolate(
        cam.unsqueeze(1),
        spatial_shape,
        mode=interpolation_mode,
        align_corners=False,
    ).squeeze(1)


def _validate_cam(input_tensor: torch.Tensor, cam: torch.Tensor) -> None:
    if input_tensor.ndim not in {3, 4, 5} or any(size == 0 for size in input_tensor.shape):
        raise ValueError("input_tensor must be a nonempty batch of 1D, 2D, or 3D spatial inputs")
    if not isinstance(cam, torch.Tensor) or not cam.is_floating_point():
        raise TypeError("cam must be a floating-point tensor")
    if (
        cam.ndim != input_tensor.ndim - 1
        or cam.shape[0] != input_tensor.shape[0]
        or any(size == 0 for size in cam.shape)
    ):
        raise ValueError("cam must have shape (N, *spatial_dims) with the input batch size and spatial rank")
    infinite = torch.isinf(cam).flatten(1).any(dim=1)
    if infinite.any():
        raise ValueError(f"cam contains infinities in samples {infinite.nonzero().flatten().tolist()}")


class ClassificationMetric:
    r"""Implements Average Drop and Increase in Confidence from ["Grad-CAM++: Improved Visual Explanations for Deep
    Convolutional Networks."](https://arxiv.org/pdf/1710.11063.pdf).

    The raw aggregated metric is computed as follows:

    $$
    \forall N, C, S_1, \ldots, S_d \in \mathbb{N},
    \forall X \in \mathbb{R}^{N \times C \times S_1 \times \cdots \times S_d},
    \forall m \in \mathcal{M}, \forall c \in \mathcal{C}, \\
    AvgDrop_{m, c}(X) = \frac{1}{N} \sum\limits_{i=1}^N f_{m, c}(X_i) \\
    IncrConf_{m, c}(X) = \frac{1}{N} \sum\limits_{i=1}^N g_{m, c}(X_i)
    $$

    where $\mathcal{C}$ is the set of class activation generators,
    $\mathcal{M}$ is the set of classification models,
    with the function $f_{m, c}$ defined as:

    $$
    \forall x \in \mathbb{R}^{3 \times H \times W},
    f_{m, c}(x) = \frac{\max(0, m(x) - m(E_{m, c}(x) * x))}{m(x)}
    $$

    where $E_{m, c}(x)$ is the class activation map of $m$ for input $x$ with method $m$,
    resized to (H, W),

    and with the function $g_{m, c}$ defined as:

    $$
    \forall x \in \mathbb{R}^{3 \times H \times W},\quad
    g_{m, c}(x) =
    \begin{cases}
        1 & \text{if } m(x) < m(E_{m, c}(x) \cdot x) \\
        0 & \text{otherwise}
    \end{cases}
    $$

    Example:
        ```python
        from functools import partial
        from torchcam.metrics import ClassificationMetric
        metric = ClassificationMetric(cam_extractor, partial(torch.softmax, dim=-1))
        metric.update(input_tensor)
        metric.summary()
        ```

    Args:
        cam_extractor: CAM extractor used to produce explanation masks
        logits_fn: optional score transform, such as softmax, used only for metric scoring
        output_fn: optional model-output adapter applied before CAM extraction and metric scoring
    """

    def __init__(
        self,
        cam_extractor: _CAMExtractor,
        logits_fn: Callable[[Any], Any] | None = None,
        *,
        output_fn: Callable[[Any], Any] | None = None,
    ) -> None:
        self.cam_extractor = cam_extractor
        self.logits_fn = logits_fn
        self.output_fn = output_fn
        self.reset()

    def update(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | list[int] | None = None,
        *,
        targets: OutputTarget | list[OutputTarget] | None = None,
    ) -> None:
        """Update the state of the metric with new predictions.

        Args:
            input_tensor: preprocessed input tensor for the model
            class_idx: class index to focus on (default: index of the top predicted class for each sample)
            targets: scalar output target shared by the batch, or one target per sample

        Raises:
            ValueError: if both class indices and output targets are provided, or selected scores are nonfinite or negative
        """
        if targets is not None and class_idx is not None:
            raise ValueError("provide either class_idx or targets, not both")
        with _model_eval(self.cam_extractor.model), _adapt_model_output(self.cam_extractor.model, self.output_fn):
            output, scores = _get_outputs(self.cam_extractor, self.logits_fn, input_tensor)
            target_fns = _resolve_targets(targets, input_tensor.shape[0]) if targets is not None else None
            cam, target_indices, selected_scores = _get_cam_and_scores(
                self.cam_extractor, output, scores, class_idx, target_fns, nonnegative=True
            )
            discard = torch.isnan(cam).reshape(input_tensor.shape[0], -1).any(dim=-1)
            nan_count = int(discard.sum().item())
            if discard.all():
                self.nan_count += nan_count
                return

            cam = _resize_cam(cam[~discard], tuple(input_tensor.shape[2:]))
            selected_scores = selected_scores[~discard]
            valid_indices, valid_targets = _filter_selection(target_indices, target_fns, ~discard)

            with self.cam_extractor._hooks_off(), torch.inference_mode():  # noqa: SLF001
                masked_input = cam.unsqueeze(1) * input_tensor[~discard]
                if input_tensor.is_floating_point():
                    masked_input = masked_input.to(input_tensor.dtype)
                _, masked_scores = _get_outputs(self.cam_extractor, self.logits_fn, masked_input)
            masked_scores = _validate_scores(
                _select_scores(masked_scores, valid_indices, valid_targets), nonnegative=True
            )
            drop = torch.relu(selected_scores - masked_scores).div(
                torch.where(selected_scores > 0, selected_scores, torch.ones_like(selected_scores))
            )
            increase = selected_scores < masked_scores

        self.drop += drop.sum().item()
        self.increase += increase.sum().item()
        self.total += cam.shape[0]
        self.nan_count += nan_count

    def summary(self) -> dict[str, float]:
        """Computes the aggregated metrics.

        Returns:
            a dictionary with the average drop and the increase in confidence

        Raises:
            AssertionError: if the metric has not been updated
        """
        if self.total == 0:
            raise AssertionError("you need to update the metric before getting the summary")

        return {
            "avg_drop": self.drop / self.total,
            "conf_increase": self.increase / self.total,
        }

    def reset(self) -> None:
        """Reset the state of the metric."""
        self.drop = 0.0
        self.increase = 0.0
        self.total = 0
        self.nan_count = 0


class DeletionInsertionMetric:
    r"""Implements deletion and insertion faithfulness metrics from ["RISE: Randomized Input Sampling for
    Explanation of Black-box Models."](https://arxiv.org/abs/1806.07421).

    Spatial positions are ranked from the highest to the lowest CAM value. Deletion progressively replaces the
    highest-ranked positions with a baseline, while insertion progressively restores them from the original input.
    The mask is shared across channels. Both scores are areas under the selected-class score curves, integrated
    against the actual perturbed fraction with :func:`torch.trapezoid`.

    Example:
        ```python
        from functools import partial
        from torchcam.metrics import DeletionInsertionMetric
        metric = DeletionInsertionMetric(cam_extractor, partial(torch.softmax, dim=-1))
        metric.update(input_tensor)
        metric.summary()
        ```

    Args:
        cam_extractor: CAM extractor used to rank spatial positions
        logits_fn: optional score transform, such as softmax, used only for metric scoring
        output_fn: optional model-output adapter applied before CAM extraction and metric scoring
        steps: maximum number of perturbation intervals
        baseline: baseline tensor, callable producing one, or ``None`` to use zeros
        batch_size: maximum number of perturbed inputs scored per model forward

    Raises:
        TypeError: if an argument has an invalid type
        ValueError: if ``steps`` or ``batch_size`` is not positive
    """

    def __init__(
        self,
        cam_extractor: _CAMExtractor,
        logits_fn: Callable[[Any], Any] | None = None,
        *,
        output_fn: Callable[[Any], Any] | None = None,
        steps: int = 20,
        baseline: torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | None = None,
        batch_size: int = 32,
    ) -> None:
        if not isinstance(steps, int) or isinstance(steps, bool):
            raise TypeError("steps must be an integer")
        if steps <= 0:
            raise ValueError("steps must be positive")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if baseline is not None and not isinstance(baseline, torch.Tensor) and not callable(baseline):
            raise TypeError("baseline must be a tensor, a callable, or None")

        self.cam_extractor = cam_extractor
        self.logits_fn = logits_fn
        self.output_fn = output_fn
        self.steps = steps
        self.baseline = baseline
        self.batch_size = batch_size
        self.reset()

    def _get_baseline(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if self.baseline is None:
            return torch.zeros_like(input_tensor)
        if isinstance(self.baseline, torch.Tensor):
            baseline = self.baseline
        else:
            baseline = self.baseline(input_tensor)
            if not isinstance(baseline, torch.Tensor):
                raise TypeError("baseline callable must return a tensor")
        try:
            return torch.broadcast_to(baseline.to(input_tensor), input_tensor.shape)
        except RuntimeError as exc:
            raise ValueError("baseline must be broadcastable to the input shape") from exc

    def _compute_curves(  # noqa: PLR0914
        self,
        input_tensor: torch.Tensor,
        baseline: torch.Tensor,
        ranks: torch.Tensor,
        target_indices: torch.Tensor | None,
        original_scores: torch.Tensor,
        targets: list[OutputTarget] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_positions = ranks.shape[1]
        step_size = (num_positions + self.steps - 1) // self.steps
        counts = [*range(0, num_positions, step_size), num_positions]
        fractions = torch.tensor(counts, device=original_scores.device, dtype=torch.float32).div_(num_positions)
        deletion = original_scores.new_empty((input_tensor.shape[0], len(counts)))
        insertion = original_scores.new_empty((input_tensor.shape[0], len(counts)))
        deletion[:, 0] = original_scores
        insertion[:, -1] = original_scores

        interior_jobs = [
            (curve_idx, point_idx, count) for point_idx, count in enumerate(counts[1:-1], 1) for curve_idx in range(2)
        ]
        # Curve 2 is the all-baseline input shared by deletion's final point and insertion's first.
        jobs = [
            (sample_idx, curve_idx, point_idx, count)
            for sample_idx in range(input_tensor.shape[0])
            for curve_idx, point_idx, count in [(2, len(counts) - 1, num_positions), *interior_jobs]
        ]

        with self.cam_extractor._hooks_off(), torch.inference_mode():  # noqa: SLF001
            for start in range(0, len(jobs), self.batch_size):
                chunk = jobs[start : start + self.batch_size]
                sample_indices = torch.tensor([job[0] for job in chunk], device=input_tensor.device)
                perturb_counts = torch.tensor([job[3] for job in chunk], device=input_tensor.device)
                relevant = ranks[sample_indices] < perturb_counts.unsqueeze(1)
                use_original = torch.where(
                    torch.tensor([job[1] for job in chunk], device=input_tensor.device).unsqueeze(1) == 1,
                    relevant,
                    ~relevant,
                )
                perturbed = torch.where(
                    use_original.unsqueeze(1),
                    input_tensor.flatten(2)[sample_indices],
                    baseline.flatten(2)[sample_indices],
                ).reshape((-1, *input_tensor.shape[1:]))
                _, perturbed_scores = _get_outputs(self.cam_extractor, self.logits_fn, perturbed)
                if targets is None:
                    indices = cast(torch.Tensor, target_indices)[sample_indices]
                    selected_targets = None
                else:
                    indices = None
                    selected_targets = [targets[idx] for idx in sample_indices.tolist()]
                selected_scores = _validate_scores(_select_scores(perturbed_scores, indices, selected_targets))

                for score, job in zip(selected_scores, chunk, strict=True):
                    if job[1] == 0:
                        deletion[job[0], job[2]] = score
                    elif job[1] == 1:
                        insertion[job[0], job[2]] = score
                    else:
                        deletion[job[0], job[2]] = score
                        insertion[job[0], 0] = score

        return fractions, deletion, insertion

    def _evaluate_cam(
        self,
        input_tensor: torch.Tensor,
        cam: torch.Tensor,
        target_indices: torch.Tensor | None,
        original_scores: torch.Tensor,
        targets: list[OutputTarget] | None,
        *,
        check_finite: bool,
    ) -> dict[str, torch.Tensor]:
        cam = cam.detach().to(device=input_tensor.device)
        if cam.dtype in {torch.float16, torch.bfloat16}:
            cam = cam.float()
        valid = ~torch.isnan(cam).flatten(1).any(dim=1)
        valid_input = input_tensor[valid]
        with torch.no_grad():
            baseline = self._get_baseline(input_tensor)[valid] if valid.any() else valid_input
        resized_cam = _resize_cam(cam, tuple(input_tensor.shape[2:]))[valid]
        if check_finite and not torch.isfinite(resized_cam).all():
            raise ValueError("resizing cam produced nonfinite values")
        order = torch.argsort(resized_cam.flatten(1), dim=1, descending=True, stable=True)
        ranks = torch.argsort(order, dim=1)
        valid_indices, valid_targets = _filter_selection(target_indices, targets, valid)
        if not original_scores.is_floating_point():
            original_scores = original_scores.float()
        fractions, deletion, insertion = self._compute_curves(
            valid_input, baseline, ranks, valid_indices, original_scores[valid], valid_targets
        )
        full_deletion = deletion.new_full((input_tensor.shape[0], fractions.numel()), float("nan"))
        full_insertion = torch.full_like(full_deletion, float("nan"))
        full_deletion[valid] = deletion
        full_insertion[valid] = insertion
        return {
            "fractions": fractions,
            "deletion": full_deletion,
            "insertion": full_insertion,
            "deletion_auc": torch.trapezoid(full_deletion, fractions, dim=1),
            "insertion_auc": torch.trapezoid(full_insertion, fractions, dim=1),
            "valid": valid,
        }

    def evaluate(
        self,
        input_tensor: torch.Tensor,
        cam: torch.Tensor,
        class_idx: int | list[int] | None = None,
        *,
        targets: OutputTarget | list[OutputTarget] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score an already-computed CAM without extraction or updating the accumulated metrics.

        Maps are resized to the input spatial shape and ranked by descending signed value, with ties in spatial
        order. No normalization, absolute value, or clamping is applied. Negative evidence is perturbed last.
        The extractor must remain open. Score transforms and targets must keep scores on the input device.

        Args:
            input_tensor: preprocessed model input, shaped ``(N, C, *spatial_dims)``
            cam: floating-point maps shaped ``(N, *map_spatial_dims)``, with the input spatial rank
            class_idx: shared class index, one per sample, or ``None`` to use original top predictions;
                select the same target that produced the supplied CAM
            targets: scalar output target shared by the batch, or one target per sample

        Returns:
            detached tensors on the input device: ``fractions`` shaped ``(K,)``, ``deletion`` and ``insertion``
            shaped ``(N, K)``, ``deletion_auc`` and ``insertion_auc`` shaped ``(N,)``, and a boolean ``valid``
            mask shaped ``(N,)``. Rows retain input order. Maps containing NaNs have false validity and NaN
            curves and AUCs. Results are not retained and do not change ``summary()`` or ``nan_count``.

        Raises:
            TypeError: if the map is not a floating-point tensor or the target selection has an invalid type
            ValueError: if shapes or targets are invalid, maps contain infinities, or selected scores are nonfinite
            RuntimeError: if the extractor has been closed
        """  # noqa: DOC502
        if targets is not None and class_idx is not None:
            raise ValueError("provide either class_idx or targets, not both")
        _validate_cam(input_tensor, cam)
        with (
            _model_eval(self.cam_extractor.model),
            self.cam_extractor._hooks_off(),  # noqa: SLF001
            _adapt_model_output(self.cam_extractor.model, self.output_fn),
            torch.no_grad(),
        ):
            _, scores = _get_outputs(self.cam_extractor, self.logits_fn, input_tensor)
            target_fns = _resolve_targets(targets, input_tensor.shape[0]) if targets is not None else None
            _, target_indices = _resolve_class_idx(scores, class_idx) if target_fns is None else (None, None)
            original_scores = _validate_scores(_select_scores(scores, target_indices, target_fns))
            return self._evaluate_cam(input_tensor, cam, target_indices, original_scores, target_fns, check_finite=True)

    def update(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | list[int] | None = None,
        *,
        targets: OutputTarget | list[OutputTarget] | None = None,
    ) -> None:
        """Update the metric with a batch of inputs.

        Args:
            input_tensor: preprocessed model input
            class_idx: shared class index, one class index per sample, or ``None`` to use original top predictions
            targets: scalar output target shared by the batch, or one target per sample

        Raises:
            ValueError: if both class indices and output targets are provided, or selected scores are nonfinite
        """
        if targets is not None and class_idx is not None:
            raise ValueError("provide either class_idx or targets, not both")
        with _model_eval(self.cam_extractor.model), _adapt_model_output(self.cam_extractor.model, self.output_fn):
            output, scores = _get_outputs(self.cam_extractor, self.logits_fn, input_tensor)
            target_fns = _resolve_targets(targets, input_tensor.shape[0]) if targets is not None else None
            cam, target_indices, original_scores = _get_cam_and_scores(
                self.cam_extractor, output, scores, class_idx, target_fns
            )
            # Preserve update's legacy NaN-only filtering for extracted maps.
            result = self._evaluate_cam(
                input_tensor, cam, target_indices, original_scores, target_fns, check_finite=False
            )

        valid = result["valid"]
        self.deletion += result["deletion_auc"][valid].sum().item()
        self.insertion += result["insertion_auc"][valid].sum().item()
        self.total += int(valid.sum().item())
        self.nan_count += int((~valid).sum().item())

    def summary(self) -> dict[str, float]:
        """Compute the mean deletion and insertion AUCs.

        Returns:
            deletion and insertion AUCs averaged over non-NaN samples

        Raises:
            AssertionError: if the metric has not been updated with a valid CAM
        """
        if self.total == 0:
            raise AssertionError("you need to update the metric before getting the summary")
        return {
            "deletion_auc": self.deletion / self.total,
            "insertion_auc": self.insertion / self.total,
        }

    def reset(self) -> None:
        """Reset the accumulated metric state."""
        self.deletion = 0.0
        self.insertion = 0.0
        self.total = 0
        self.nan_count = 0
