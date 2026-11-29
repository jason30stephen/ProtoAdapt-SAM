from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _apply_valid_mask(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if valid_mask is None:
        return pred, target, None
    valid_mask = valid_mask.to(dtype=pred.dtype, device=pred.device)
    if valid_mask.shape[-2:] != pred.shape[-2:]:
        valid_mask = F.interpolate(valid_mask, size=pred.shape[-2:], mode="nearest")
    if valid_mask.shape[0] != pred.shape[0]:
        if pred.shape[0] % valid_mask.shape[0] == 0:
            valid_mask = valid_mask.repeat_interleave(pred.shape[0] // valid_mask.shape[0], dim=0)
        else:
            raise RuntimeError(f"valid_mask batch mismatch: pred={pred.shape}, valid={valid_mask.shape}")
    return pred * valid_mask, target * valid_mask, valid_mask


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Args:
      pred:   [B, 1, H, W] in [0, 1]
      target: [B, 1, H, W] in {0, 1}
    """
    pred, target, valid_mask = _apply_valid_mask(pred, target, valid_mask)
    pred = pred.contiguous().view(pred.size(0), -1)
    target = target.contiguous().view(target.size(0), -1)

    inter = (pred * target).sum(dim=1)
    den = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2.0 * inter + eps) / (den + eps)
    return 1.0 - dice.mean()


def bce_dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if valid_mask is None:
        bce = F.binary_cross_entropy(pred, target)
    else:
        valid_mask = valid_mask.to(dtype=pred.dtype, device=pred.device)
        if valid_mask.shape[-2:] != pred.shape[-2:]:
            valid_mask = F.interpolate(valid_mask, size=pred.shape[-2:], mode="nearest")
        bce_map = F.binary_cross_entropy(pred, target, reduction="none")
        bce = (bce_map * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    dsc = dice_loss(pred, target, valid_mask=valid_mask)
    return bce + dsc


def bce_dice_loss_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if valid_mask is None:
        bce = F.binary_cross_entropy_with_logits(logits, target)
    else:
        valid_mask = valid_mask.to(dtype=logits.dtype, device=logits.device)
        if valid_mask.shape[-2:] != logits.shape[-2:]:
            valid_mask = F.interpolate(valid_mask, size=logits.shape[-2:], mode="nearest")
        bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (bce_map * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    dsc = dice_loss(torch.sigmoid(logits), target, valid_mask=valid_mask)
    return bce + dsc


def boundary_from_mask(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """
    Morphological boundary: dilate(mask) - erode(mask).

    Args:
      mask: [B, 1, H, W] in {0,1}

    Returns:
      boundary: [B, 1, H, W] in [0,1]
    """
    pad = kernel_size // 2
    dilate = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    erode = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=pad)
    boundary = (dilate - erode).clamp(0.0, 1.0)
    return boundary


def _dilate_boundary(boundary: torch.Tensor, radius: int) -> torch.Tensor:
    radius = int(radius)
    if radius <= 0:
        return boundary
    kernel_size = 2 * radius + 1
    return F.max_pool2d(boundary, kernel_size=kernel_size, stride=1, padding=radius).clamp(0.0, 1.0)


def build_boundary_target(mask: torch.Tensor) -> torch.Tensor:
    """Build the fixed soft LoRA boundary target used by the current model."""
    boundary = boundary_from_mask(mask, kernel_size=3)
    wide = _dilate_boundary(boundary, radius=1)
    outer = (wide - boundary).clamp(0.0, 1.0)
    return (boundary + 0.2 * outer).clamp(0.0, 1.0)


def boundary_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    logits: Optional[torch.Tensor] = None,
    pos_weight: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fixed logits BCE + Dice boundary loss; falls back to probability BCE if logits are absent."""
    valid = None
    if valid_mask is not None:
        valid = valid_mask.to(dtype=pred.dtype, device=pred.device)
        if valid.shape[-2:] != pred.shape[-2:]:
            valid = F.interpolate(valid, size=pred.shape[-2:], mode="nearest")
        if valid.shape[0] != pred.shape[0]:
            if pred.shape[0] % valid.shape[0] == 0:
                valid = valid.repeat_interleave(pred.shape[0] // valid.shape[0], dim=0)
            else:
                raise RuntimeError(f"valid_mask batch mismatch: pred={pred.shape}, valid={valid.shape}")
    if logits is None:
        if valid is None:
            cls = F.binary_cross_entropy(pred, target)
        else:
            cls_map = F.binary_cross_entropy(pred, target, reduction="none")
            cls = (cls_map * valid).sum() / valid.sum().clamp_min(1.0)
        dsc = dice_loss(pred, target, valid_mask=valid)
    else:
        if valid is None:
            cls = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        else:
            cls_map = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
            cls = (cls_map * valid).sum() / valid.sum().clamp_min(1.0)
        dsc = dice_loss(torch.sigmoid(logits), target, valid_mask=valid)
    return cls + dsc


def boundary_iou_f1(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    target_threshold: float = 0.5,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pred_bin = pred >= float(threshold)
    target_bin = target >= float(target_threshold)
    tp = torch.logical_and(pred_bin, target_bin).sum(dim=(1, 2, 3)).float()
    fp = torch.logical_and(pred_bin, torch.logical_not(target_bin)).sum(dim=(1, 2, 3)).float()
    fn = torch.logical_and(torch.logical_not(pred_bin), target_bin).sum(dim=(1, 2, 3)).float()
    iou = (tp + eps) / (tp + fp + fn + eps)
    f1 = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    return iou.mean(), f1.mean()
