"""Loss functions for Face Expression Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification.

    Focal loss down-weights easy examples and focuses training on hard
    negatives.  Optionally accepts per-class weights to handle class imbalance.

    Reference:
        Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
        https://arxiv.org/abs/1708.02002

    Args:
        gamma: Focusing parameter (>= 0).  ``gamma=0`` is equivalent to
            standard cross-entropy loss.
        weight: Optional 1-D tensor of per-class weights of length
            ``num_classes``.  Passed directly to
            :func:`torch.nn.functional.cross_entropy`.
        reduction: Specifies the reduction to apply to the output:
            ``"mean"`` | ``"sum"`` | ``"none"``.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        # Register as buffer so it moves with the module on .to(device) calls.
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight: torch.Tensor | None = None  # type: ignore[assignment]

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            inputs: Raw logits of shape ``(B, C)``.
            targets: Integer class labels of shape ``(B,)``.

        Returns:
            Scalar loss tensor (when ``reduction`` is ``"mean"`` or ``"sum"``).
        """
        # Retrieve weight buffer (may be None).
        weight: torch.Tensor | None = getattr(self, "weight", None)

        # Standard cross-entropy gives log-probabilities via log-softmax.
        log_p = F.log_softmax(inputs, dim=1)
        # Gather log-probability of the true class: shape (B,)
        log_p_t = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = log_p_t.exp()

        # Focal weight (1 - p_t)^gamma
        focal_weight = (1.0 - p_t) ** self.gamma
        loss = -focal_weight * log_p_t  # shape (B,)

        # Apply optional class weights.
        if weight is not None:
            class_w = weight[targets]
            loss = loss * class_w

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def create_loss(
    use_focal: bool = False,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.1,
    num_classes: int = 3,
    class_weights: list[float] | None = None,
) -> nn.Module:
    """Factory function to create a classification loss module.

    Args:
        use_focal: If ``True``, return a :class:`FocalLoss` instance.
            Otherwise, return a :class:`~torch.nn.CrossEntropyLoss` with
            label smoothing.
        focal_gamma: Focusing parameter for :class:`FocalLoss`.
        label_smoothing: Label smoothing factor for
            :class:`~torch.nn.CrossEntropyLoss` (ignored when
            ``use_focal=True``).
        num_classes: Number of classes.  Only used to validate
            *class_weights* length.
        class_weights: Optional per-class weights as a plain Python list of
            floats.  Length must equal *num_classes*.

    Returns:
        An :class:`~torch.nn.Module` that accepts ``(logits, targets)`` and
        returns a scalar loss.

    Raises:
        ValueError: If *class_weights* is provided but its length does not
            match *num_classes*.
    """
    weight_tensor: torch.Tensor | None = None
    if class_weights is not None:
        if len(class_weights) != num_classes:
            raise ValueError(
                f"class_weights must have length {num_classes}, "
                f"got {len(class_weights)}"
            )
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32)

    if use_focal:
        return FocalLoss(gamma=focal_gamma, weight=weight_tensor)

    return nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=label_smoothing,
    )
