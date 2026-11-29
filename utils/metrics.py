from typing import Dict, List

import torch


def binary_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    """
    Args:
      pred:   [B, 1, H, W]
      target: [B, 1, H, W]
    """
    pred_bin = (pred >= threshold).float()
    target = (target > 0.5).float()

    inter = (pred_bin * target).sum(dim=(1, 2, 3))
    union = (pred_bin + target - pred_bin * target).sum(dim=(1, 2, 3))
    return (inter + eps) / (union + eps)


class FewShotMetricMeter:
    """
    Standard few-shot segmentation metric accumulator.

    mIoU:
      accumulate foreground intersection/union for each target class,
      then average class IoUs over the evaluation class set.

    FB-IoU:
      accumulate foreground/background intersection/union globally.
    """

    def __init__(self, class_ids: List[int], threshold: float = 0.5, eps: float = 1e-6) -> None:
        self.class_ids = [int(cid) for cid in class_ids]
        self.threshold = threshold
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.class_inter: Dict[int, float] = {cid: 0.0 for cid in self.class_ids}
        self.class_union: Dict[int, float] = {cid: 0.0 for cid in self.class_ids}
        self.fg_inter = 0.0
        self.fg_union = 0.0
        self.bg_inter = 0.0
        self.bg_union = 0.0

    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        class_id: torch.Tensor,
        valid_mask: torch.Tensor = None,
    ) -> None:
        pred_bin = (pred >= self.threshold)
        target_bin = (target > 0.5)
        valid_bin = None
        if valid_mask is not None:
            valid_mask = valid_mask.to(device=pred.device)
            if valid_mask.shape[-2:] != pred.shape[-2:]:
                valid_mask = torch.nn.functional.interpolate(
                    valid_mask.float(),
                    size=pred.shape[-2:],
                    mode="nearest",
                )
            valid_bin = valid_mask > 0.5

        for b in range(pred_bin.shape[0]):
            cid = int(class_id[b].item())
            if cid not in self.class_inter:
                continue

            pred_fg = pred_bin[b, 0]
            target_fg = target_bin[b, 0]
            valid = valid_bin[b, 0] if valid_bin is not None else torch.ones_like(target_fg, dtype=torch.bool)

            fg_inter = float(torch.logical_and(torch.logical_and(pred_fg, target_fg), valid).sum().item())
            fg_union = float(torch.logical_and(torch.logical_or(pred_fg, target_fg), valid).sum().item())

            pred_bg = torch.logical_not(pred_fg)
            target_bg = torch.logical_not(target_fg)
            bg_inter = float(torch.logical_and(torch.logical_and(pred_bg, target_bg), valid).sum().item())
            bg_union = float(torch.logical_and(torch.logical_or(pred_bg, target_bg), valid).sum().item())

            self.class_inter[cid] += fg_inter
            self.class_union[cid] += fg_union
            self.fg_inter += fg_inter
            self.fg_union += fg_union
            self.bg_inter += bg_inter
            self.bg_union += bg_union

    def synchronize_between_processes(self, device: torch.device) -> None:
        """Sum local metric accumulators when evaluation runs under DDP."""
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return

        values = []
        for cid in self.class_ids:
            values.extend((self.class_inter[cid], self.class_union[cid]))
        values.extend((self.fg_inter, self.fg_union, self.bg_inter, self.bg_union))
        totals = torch.tensor(values, dtype=torch.float64, device=device)
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)

        offset = 0
        for cid in self.class_ids:
            self.class_inter[cid] = float(totals[offset].item())
            self.class_union[cid] = float(totals[offset + 1].item())
            offset += 2
        self.fg_inter = float(totals[offset].item())
        self.fg_union = float(totals[offset + 1].item())
        self.bg_inter = float(totals[offset + 2].item())
        self.bg_union = float(totals[offset + 3].item())

    def compute(self) -> Dict[str, object]:
        per_class_iou: Dict[int, float] = {}
        class_ious = []
        evaluated_class_ids = []

        for cid in self.class_ids:
            if self.class_union[cid] > 0.0:
                iou = (self.class_inter[cid] + self.eps) / (self.class_union[cid] + self.eps)
                per_class_iou[cid] = float(iou)
                class_ious.append(float(iou))
                evaluated_class_ids.append(cid)
            else:
                per_class_iou[cid] = None

        miou = float(sum(class_ious) / len(class_ious)) if class_ious else 0.0
        fg_iou = float((self.fg_inter + self.eps) / (self.fg_union + self.eps))
        bg_iou = float((self.bg_inter + self.eps) / (self.bg_union + self.eps))
        fb_iou = float((fg_iou + bg_iou) * 0.5)

        return {
            "mIoU": miou,
            "FB-IoU": fb_iou,
            "fg_IoU": fg_iou,
            "bg_IoU": bg_iou,
            "per_class_iou": per_class_iou,
            "evaluated_class_ids": evaluated_class_ids,
        }
