import argparse
import math
import os
import re
import random
import sys
from pathlib import Path
import time
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR in sys.path:
    sys.path.remove(PROJECT_ROOT_STR)
sys.path.insert(0, PROJECT_ROOT_STR)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.backends import cudnn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

import importlib

_temp_parser = argparse.ArgumentParser(add_help=False)
_temp_parser.add_argument("--config", type=str, default="config", help="Training/runtime config module (default: config)")
_known_args, _ = _temp_parser.parse_known_args()
try:
    _config_module = importlib.import_module(_known_args.config)
    Config = _config_module.Config
except ImportError as e:
    print(f"Error: Could not import config module '{_known_args.config}'. Make sure the file exists.")
    sys.exit(1)
from datasets import DistributedEpisodeSampler, EpisodeSampler, build_fewshot_dataset, dataset_name, get_fold_splits
from datasets.episode_sampler import build_worker_init_fn
from models import FewShotSAM
from utils import (
    boundary_iou_f1,
    boundary_loss,
    bce_dice_loss,
    build_boundary_target,
)
from utils.metrics import FewShotMetricMeter


class _FilteredTee:
    """Write everything to a log file, but only keep selected lines in terminal."""

    def __init__(self, terminal, log_path: Path) -> None:
        self.terminal = terminal
        self.log_path = log_path
        self._fh = log_path.open("a", encoding="utf-8")
        self._buf = ""

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

    def flush(self) -> None:
        try:
            self.terminal.flush()
        except Exception:
            pass
        try:
            self._fh.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        return bool(getattr(self.terminal, "isatty", lambda: False)())

    def _keep_in_terminal(self, line: str) -> bool:
        s = line.strip("\n")
        if not s:
            return True
        if s.startswith("-" * 20):
            return True
        if s.startswith("Fold ") or s.startswith("Epoch ") or s.startswith("Saved new best checkpoint"):
            return True
        if s.startswith("[EpisodeSampling]"):
            return True
        if "Train Start" in s:
            return True
        if "---" in s:
            return True
        if "***" in s:
            return True
        if "Epoch " in s and ("Train" in s or "Test" in s):
            return True
        return False

    def _terminal_line(self, line: str) -> str:
        s = line.strip("\n")
        if not s.startswith("Fold "):
            return line
        match = re.match(
            r"^(Fold \d+ Shot \d+ Epoch \d+ Step \d+/\d+).*(Epoch Time [0-9.]+)$",
            s,
        )
        if match is None:
            return line
        return f"{match.group(1)} {match.group(2)}\n"

    def write(self, data: str) -> int:
        self._fh.write(data)
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line_out = line + "\n"
            if self._keep_in_terminal(line_out):
                try:
                    self.terminal.write(self._terminal_line(line_out))
                except Exception:
                    pass
        return len(data)


def set_seed(seed: int, deterministic: bool = True, benchmark: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    cudnn.deterministic = deterministic
    cudnn.benchmark = benchmark
    try:
        torch.use_deterministic_algorithms(deterministic)
    except Exception:
        pass


def build_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _init_distributed() -> tuple[bool, int, int, int]:
    """Initialize one CUDA process per GPU when launched with torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1
    if not torch.cuda.is_available():
        raise RuntimeError("DDP requires CUDA, but CUDA is not available.")
    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError("DDP must be launched with torchrun so LOCAL_RANK is set.")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ.get("RANK", local_rank))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return True, rank, local_rank, world_size


def _sum_across_processes(values: list[float], device: torch.device, enabled: bool) -> list[float]:
    totals = torch.tensor(values, dtype=torch.float64, device=device)
    if enabled:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return [float(value) for value in totals.cpu().tolist()]


def _resize_boundary_target(target: torch.Tensor, size: tuple, mode: str) -> torch.Tensor:
    if mode == "bilinear":
        return F.interpolate(target, size=size, mode="bilinear", align_corners=False)
    return F.interpolate(target, size=size, mode="nearest")


def _align_boundary_batch(target: torch.Tensor, pred_batch: int, pred_shape: torch.Size) -> torch.Tensor:
    if target.shape[0] == pred_batch:
        return target
    if pred_batch % target.shape[0] == 0:
        rep = pred_batch // target.shape[0]
        return target.repeat_interleave(rep, dim=0)
    raise RuntimeError(f"B_true batch mismatch cannot be aligned: pred={pred_shape}, b_true={target.shape}")


def _build_lora_boundary_target(
    mask: torch.Tensor,
    cfg: Config,
    valid_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, str, Optional[torch.Tensor]]:
    target = build_boundary_target((mask > 0.5).float())
    if valid_mask is not None:
        target = target * valid_mask.float()
    return target, "bilinear", valid_mask


def _lora_boundary_metrics(
    preds: list[torch.Tensor],
    target: torch.Tensor,
    interp_mode: str,
    cfg: Config,
    valid_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(preds) == 0:
        zero = target.new_tensor(0.0)
        return zero, zero
    bd_ious = []
    bd_f1s = []
    for pred in preds:
        target_rs = _resize_boundary_target(target, size=pred.shape[-2:], mode=interp_mode)
        target_rs = _align_boundary_batch(target_rs, pred.shape[0], pred.shape)
        if valid_mask is not None:
            valid_rs = _resize_boundary_target(valid_mask.float(), size=pred.shape[-2:], mode="nearest")
            valid_rs = _align_boundary_batch(valid_rs, pred.shape[0], pred.shape) > 0.5
            pred_eval = pred.detach() * valid_rs.float()
            target_eval = target_rs.detach() * valid_rs.float()
        else:
            pred_eval = pred.detach()
            target_eval = target_rs.detach()
        iou_i, f1_i = boundary_iou_f1(pred_eval, target_eval)
        bd_ious.append(iou_i)
        bd_f1s.append(f1_i)
    return torch.stack(bd_ious).mean(), torch.stack(bd_f1s).mean()


def _gr_basic_stats(g_r: torch.Tensor) -> dict[str, float]:
    g = g_r.detach().float().clamp(0.0, 1.0)
    entropy = -(g * (g + 1e-6).log() + (1.0 - g) * (1.0 - g + 1e-6).log()).mean()
    return {
        "area": float((g >= 0.5).float().mean().item()),
        "entropy": float(entropy.item()),
        "max": float(g.max().item()),
        "mean": float(g.mean().item()),
    }


def _unwrap_model(model: FewShotSAM) -> FewShotSAM:
    return model.module if hasattr(model, "module") else model


def _gr_quality_metrics(
    g_r: torch.Tensor,
    target: torch.Tensor,
    cfg: Config,
    valid_mask: Optional[torch.Tensor] = None,
) -> dict[str, float]:
    g = F.interpolate(
        g_r.detach().float(),
        size=target.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0)
    target_bin = (target.detach() > 0.5)
    valid_bin = None
    if valid_mask is not None:
        valid_bin = F.interpolate(valid_mask.detach().float(), size=target.shape[-2:], mode="nearest") > 0.5
    pred_bin = g >= float(0.5)
    if valid_bin is not None:
        pred_bin = torch.logical_and(pred_bin, valid_bin)
        target_bin = torch.logical_and(target_bin, valid_bin)
    eps = 1e-6
    inter = torch.logical_and(pred_bin, target_bin).sum(dim=(1, 2, 3)).float()
    pred_sum = pred_bin.sum(dim=(1, 2, 3)).float()
    target_sum = target_bin.sum(dim=(1, 2, 3)).float()
    union = torch.logical_or(pred_bin, target_bin).sum(dim=(1, 2, 3)).float()
    precision = (inter + eps) / (pred_sum + eps)
    recall = (inter + eps) / (target_sum + eps)
    iou = (inter + eps) / (union + eps)
    f1 = (2.0 * precision * recall + eps) / (precision + recall + eps)
    basic = _gr_basic_stats(g)

    box_recalls = []
    pos_hits = []
    for b in range(g.shape[0]):
        pred_2d = pred_bin[b, 0]
        target_2d = target_bin[b, 0]
        if target_2d.sum() == 0:
            box_recalls.append(g.new_tensor(1.0))
            pos_hits.append(g.new_tensor(1.0))
            continue
        ys, xs = torch.where(pred_2d)
        if ys.numel() == 0:
            box_recalls.append(g.new_tensor(0.0))
        else:
            y0, y1 = ys.min(), ys.max()
            x0, x1 = xs.min(), xs.max()
            inside = target_2d[y0:y1 + 1, x0:x1 + 1].sum().float()
            box_recalls.append(inside / target_2d.sum().float().clamp_min(1.0))
        max_idx = torch.argmax(g[b, 0].reshape(-1))
        y = max_idx // g.shape[-1]
        x = max_idx % g.shape[-1]
        pos_hits.append(target_2d[y, x].float())

    return {
        "iou": float(iou.mean().item()),
        "f1": float(f1.mean().item()),
        "precision": float(precision.mean().item()),
        "recall": float(recall.mean().item()),
        "area": basic["area"],
        "entropy": basic["entropy"],
        "max": basic["max"],
        "mean": basic["mean"],
        "box_recall": float(torch.stack(box_recalls).mean().item()),
        "pos_hit": float(torch.stack(pos_hits).mean().item()),
    }


def _gr_region_means(
    g_r: torch.Tensor,
    score_gr: Optional[torch.Tensor],
    target: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> dict[str, float]:
    g = F.interpolate(
        g_r.detach().float(),
        size=target.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    target_bin = target.detach() > 0.5
    valid_bin = None
    if valid_mask is not None:
        valid_bin = F.interpolate(valid_mask.detach().float(), size=target.shape[-2:], mode="nearest") > 0.5
    bg_bin = ~target_bin
    if valid_bin is not None:
        target_bin = torch.logical_and(target_bin, valid_bin)
        bg_bin = torch.logical_and(bg_bin, valid_bin)
    fg_den = target_bin.float().sum().clamp_min(1.0)
    bg_den = bg_bin.float().sum().clamp_min(1.0)
    stats = {
        "gr_fg_mean": float(g.masked_select(target_bin).sum().item() / fg_den.item()),
        "gr_bg_mean": float(g.masked_select(bg_bin).sum().item() / bg_den.item()),
        "score_fg_mean": 0.0,
        "score_bg_mean": 0.0,
    }
    if score_gr is not None:
        score = F.interpolate(
            score_gr.detach().float(),
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        stats["score_fg_mean"] = float(score.masked_select(target_bin).sum().item() / fg_den.item())
        stats["score_bg_mean"] = float(score.masked_select(bg_bin).sum().item() / bg_den.item())
    return stats


def parse_args() -> argparse.Namespace:
    defaults = Config()

    parser = argparse.ArgumentParser("Few-shot Segmentation (SAM + LoRA)")
    parser.add_argument("--config", type=str, default="config", help="Training/runtime config module (default: config)")
    parser.add_argument("--dataset", type=str, default=getattr(defaults, "dataset", "isaid"), choices=["isaid"])
    parser.add_argument("--data-root", type=str, default=defaults.data_root)
    parser.add_argument("--sam-checkpoint", type=str, default=defaults.sam_checkpoint)
    parser.add_argument("--fold", type=int, default=defaults.fold, choices=[0, 1, 2, 3])
    parser.add_argument("--k-shot", type=int, default=defaults.k_shot, choices=[1, 5])
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--accumulation-steps", type=int, default=defaults.accumulation_steps)
    parser.add_argument("--episodes-per-epoch", type=int, default=defaults.train_episodes_per_epoch)
    parser.add_argument("--val-episodes", type=int, default=defaults.val_episodes)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--eval-subset", type=str, default=defaults.eval_subset, choices=["train", "val"])
    parser.add_argument("--fss-list-root", type=str, default=defaults.fss_list_root)
    parser.add_argument("--init-loss-weight", type=float, default=defaults.init_loss_weight)
    parser.add_argument("--grad-clip-norm", type=float, default=defaults.grad_clip_norm)
    parser.add_argument("--moe-entropy-warmup-epochs", type=int, default=defaults.moe_entropy_warmup_epochs)
    parser.add_argument("--save-dir", type=str, default=defaults.save_dir)
    parser.add_argument("--exp-tag", type=str, default=defaults.exp_tag)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", type=str, default=defaults.device)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    distributed, rank, local_rank, world_size = _init_distributed()
    is_main_process = rank == 0

    cfg = Config(
        dataset=args.dataset,
        data_root=args.data_root,
        sam_checkpoint=args.sam_checkpoint,
        fold=args.fold,
        k_shot=args.k_shot,
        image_size=args.image_size,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        train_episodes_per_epoch=args.episodes_per_epoch,
        val_episodes=args.val_episodes,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        eval_subset=args.eval_subset,
        fss_list_root=args.fss_list_root,
        save_dir=args.save_dir,
        exp_tag=args.exp_tag,
        seed=args.seed,
        device=args.device,
    )
    cfg.init_loss_weight = max(0.0, float(args.init_loss_weight))
    cfg.grad_clip_norm = max(0.0, float(args.grad_clip_norm))
    cfg.moe_entropy_warmup_epochs = max(0, int(args.moe_entropy_warmup_epochs))
    if distributed and cfg.device != "cuda":
        raise ValueError("DDP requires --device cuda.")
    if is_main_process:
        cfg.ensure_dirs()
    ds_name = dataset_name(cfg)
    fold_splits = get_fold_splits(ds_name)
    if int(cfg.fold) not in fold_splits:
        raise ValueError(f"Unsupported fold={cfg.fold} for dataset={ds_name}.")

    # Write all verbose debug logs into a txt file; keep terminal clean.
    ckpt_root = Path(cfg.save_dir) / ds_name
    ckpt_dir = ckpt_root / f"fold{cfg.fold}" / f"shot{cfg.k_shot}"
    if is_main_process:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()
    exp_tag = getattr(cfg, "exp_tag", "resnet50_baseline")
    debug_log_path = ckpt_dir / f"{exp_tag}_debug.txt"
    original_stdout = sys.stdout
    if is_main_process:
        sys.stdout = _FilteredTee(original_stdout, debug_log_path)
    else:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")

    set_seed(cfg.seed, deterministic=cfg.deterministic, benchmark=cfg.benchmark)
    print(f"Train config: {cfg}")
    print(f"Distributed={distributed}, world_size={world_size}, "
          f"global_effective_batch={cfg.batch_size * world_size * cfg.accumulation_steps}")
    final_seg_loss_name = "bce_dice"
    print(f"Final segmentation loss: {final_seg_loss_name}")

    device = torch.device("cuda", local_rank) if distributed else build_device(cfg.device)
    if sys.platform == "darwin" and int(getattr(cfg, "num_workers", 0)) > 0:
        print(
            "[DataLoader] macOS detected; forcing num_workers=0 to avoid "
            "'Too many open files' from repeated worker process spawning."
        )
        cfg.num_workers = 0
    loader_generator = torch.Generator()
    loader_generator.manual_seed(cfg.seed + rank)
    worker_init_fn = build_worker_init_fn(cfg.seed + rank * 10_000)

    train_ds = build_fewshot_dataset(
        cfg=cfg,
        split="train",
        episodes=cfg.train_episodes_per_epoch,
        seed=cfg.seed,
    )
    val_ds = build_fewshot_dataset(
        cfg=cfg,
        split="val",
        episodes=cfg.val_episodes,
        seed=cfg.seed + 1,
    )

    if distributed:
        per_step_episodes = world_size * cfg.batch_size
        if len(train_ds) % per_step_episodes != 0:
            raise ValueError(
                "train_episodes_per_epoch must be divisible by world_size * per-process batch_size "
                f"for DDP. Got {len(train_ds)} episodes, world_size={world_size}, "
                f"batch_size={cfg.batch_size}."
            )
        if len(val_ds) % per_step_episodes != 0:
            raise ValueError(
                "val_episodes must be divisible by world_size * per-process batch_size "
                f"for DDP. Got {len(val_ds)} episodes, world_size={world_size}, "
                f"batch_size={cfg.batch_size}."
            )
        train_sampler = DistributedEpisodeSampler(
            len(train_ds), num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed
        )
        val_sampler = DistributedEpisodeSampler(
            len(val_ds), num_replicas=world_size, rank=rank, shuffle=False, seed=cfg.seed
        )
    else:
        train_sampler = EpisodeSampler(len(train_ds), shuffle=True, seed=cfg.seed)
        val_sampler = EpisodeSampler(len(val_ds), shuffle=False, seed=cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        worker_init_fn=worker_init_fn,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        sampler=val_sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=loader_generator,
    )

    model = FewShotSAM(cfg).to(device)
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    warmup_epochs = max(0, int(getattr(cfg, "warmup_epochs", 0)))
    if warmup_epochs > 0:
        cosine_epochs = max(1, int(cfg.max_epochs) - warmup_epochs)

        def lr_lambda(epoch_idx: int) -> float:
            if epoch_idx < warmup_epochs:
                progress = float(epoch_idx) / float(max(1, warmup_epochs))
                return 1e-3 + (1.0 - 1e-3) * progress
            cosine_step = min(epoch_idx - warmup_epochs, cosine_epochs)
            return 0.5 * (1.0 + math.cos(math.pi * float(cosine_step) / float(cosine_epochs)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs)

    best_miou = -1.0
    best_fbiou = -1.0
    best_path = ckpt_dir / f"{exp_tag}_best.pth"

    start_train = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        start_epoch = time.time()
        train_sampler.set_epoch(epoch)
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        base_model = _unwrap_model(model)
        if hasattr(base_model, "set_moe_epoch"):
            base_model.set_moe_epoch(epoch)

        model.train()
        running_loss = 0.0
        running_bd_iou = 0.0
        running_bd_f1 = 0.0
        running_bd_count = 0
        last_grad_norm = None
        optimizer.zero_grad(set_to_none=True)
        if epoch == 1 :
            print("-----------------------------------------------------------------------------------------------------------")
            print("                                               Train Start")
            print("-----------------------------------------------------------------------------------------------------------")
        for step, batch in enumerate(train_loader, start=1):
            I_s = batch["I_s"].to(device)  # [B, K, 3, H, W]
            M_s = batch["M_s"].to(device)  # [B, K, 1, H, W]
            I_q = batch["I_q"].to(device)  # [B, 3, H, W]
            M_q = batch["M_q"].to(device)  # [B, 1, H, W]
            valid_q = batch.get("valid_q")
            valid_q = valid_q.to(device) if valid_q is not None else None
            support_fg_pixels = batch.get("support_fg_pixels")
            support_fg_ratio = batch.get("support_fg_ratio")
            query_fg_pixels = batch.get("query_fg_pixels")

            out = model(I_s=I_s, M_s=M_s, I_q=I_q)
            gr_stats = _gr_basic_stats(out["G_r"])
            # Segmentation loss (query GT mask stays in train.py only).
            l_seg = bce_dice_loss(out["M_ref"], M_q, valid_mask=valid_q)
            init_loss_weight = (
                float(getattr(cfg, "init_loss_weight", 0.0))
            )
            if init_loss_weight > 0.0 and "M_init" in out:
                l_init = bce_dice_loss(out["M_init"], M_q, valid_mask=valid_q)
            else:
                l_init = l_seg.new_tensor(0.0)
            # LoRA internal boundary supervision (blocks 23 and 31).
            b_true, bd_target_interp, bd_valid = _build_lora_boundary_target(M_q, cfg, valid_mask=valid_q)
            lora_preds = out.get("B_lora", []) or []
            lora_logits = out.get("B_lora_logits", []) or []
            bd_pos_ratio = b_true.mean().detach()
            bd_pred_mean = l_seg.new_tensor(0.0)
            bd_pred_std = l_seg.new_tensor(0.0)
            bd_pos_weight_mean = l_seg.new_tensor(0.0)
            bd_pos_weight_max = l_seg.new_tensor(0.0)
            bd_iou = l_seg.new_tensor(0.0)
            bd_f1 = l_seg.new_tensor(0.0)
            if len(lora_preds) == 0:
                l_lora_bd = l_seg.new_tensor(0.0)
            else:
                l_lora_bd = l_seg.new_tensor(0.0)
                pred_means = []
                pred_stds = []
                pos_weights = []
                for pred_idx, pred in enumerate(lora_preds):
                    b_true_rs = _resize_boundary_target(b_true, size=pred.shape[-2:], mode=bd_target_interp)
                    b_true_rs = _align_boundary_batch(b_true_rs, pred.shape[0], pred.shape)
                    logits = lora_logits[pred_idx] if pred_idx < len(lora_logits) else None
                    pos_weight = None
                    if logits is not None:
                        if bd_valid is not None:
                            valid_rs = _resize_boundary_target(bd_valid.float(), size=pred.shape[-2:], mode="nearest")
                            valid_rs = _align_boundary_batch(valid_rs, pred.shape[0], pred.shape)
                            pos_ratio = (
                                (b_true_rs.detach() * valid_rs).sum() / valid_rs.sum().clamp_min(1.0)
                            ).clamp_min(1e-4)
                        else:
                            pos_ratio = b_true_rs.detach().mean().clamp_min(1e-4)
                        pos_weight = ((1.0 - pos_ratio) / pos_ratio).clamp(max=20.0)
                        pos_weights.append(pos_weight.detach())
                    l_lora_bd = l_lora_bd + boundary_loss(
                        pred,
                        b_true_rs,
                        logits=logits,
                        pos_weight=pos_weight,
                        valid_mask=bd_valid,
                    )
                    pred_detached = pred.detach()
                    pred_means.append(pred_detached.mean())
                    pred_stds.append(pred_detached.std(unbiased=False))
                l_lora_bd = l_lora_bd / max(len(lora_preds), 1)
                bd_pred_mean = torch.stack(pred_means).mean()
                bd_pred_std = torch.stack(pred_stds).mean()
                if len(pos_weights) > 0:
                    bd_pos_weight_mean = torch.stack(pos_weights).mean()
                    bd_pos_weight_max = torch.stack(pos_weights).max()
                bd_iou, bd_f1 = _lora_boundary_metrics(lora_preds, b_true, bd_target_interp, cfg, valid_mask=bd_valid)

            l_moe_entropy = out.get("L_moe_entropy", l_seg.new_tensor(0.0))
            moe_entropy_weight = 0.0
            moe_entropy_warmup_epochs = int(getattr(cfg, "moe_entropy_warmup_epochs", 0))
            if moe_entropy_warmup_epochs <= 0 or epoch <= moe_entropy_warmup_epochs:
                moe_entropy_weight = float(getattr(cfg, "moe_entropy_lambda", 0.0))
            moe_entropy_blocks = int(out.get("moe_entropy_blocks", 0))
            lambda_bd = float(getattr(cfg, "LAMBDA_LORA_BD", 0.0))
            lora_bd_start_epoch = int(getattr(cfg, "lora_bd_start_epoch", 4))
            lora_bd_warmup_epochs = max(1, int(getattr(cfg, "lora_bd_warmup_epochs", 5)))
            if lambda_bd <= 0.0 or epoch < lora_bd_start_epoch:
                bd_weight = 0.0
            else:
                progress = (epoch - lora_bd_start_epoch + 1) / lora_bd_warmup_epochs
                bd_weight = lambda_bd * min(1.0, progress)
            loss = (
                l_seg
                + init_loss_weight * l_init
                + bd_weight * l_lora_bd
                + moe_entropy_weight * l_moe_entropy
            )
            l_bd = l_lora_bd

            loss_to_backward = loss / cfg.accumulation_steps
            loss_to_backward.backward()

            if step % cfg.accumulation_steps == 0 or step == len(train_loader):
                grad_clip_norm = float(getattr(cfg, "grad_clip_norm", 0.0))
                if grad_clip_norm > 0.0:
                    last_grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()
            if len(lora_preds) > 0:
                running_bd_iou += float(bd_iou.item())
                running_bd_f1 += float(bd_f1.item())
                running_bd_count += 1

            if step == 1 :
                print(f"-----------------------------------------------Epoch {epoch} Train-----------------------------------------------")
            if step % 50 == 0 :
                epoch_time = time.time() - start_epoch
                print(
                    f"Fold {cfg.fold} Shot {cfg.k_shot} Epoch {epoch:02d} "
                    f"Step {step:04d}/{len(train_loader)} "
                    f"LR {optimizer.param_groups[0]['lr']:.6f} "
                    f"Loss {loss.item():.4f} Seg {l_seg.item():.4f} "
                    f"Init {l_init.item():.4f} InitW {init_loss_weight:.4f} "
                    f"Bd {l_bd.item():.4f} BdW {bd_weight:.5f} "
                    f"BdPos {bd_pos_ratio.item():.4f} BdPred {bd_pred_mean.item():.4f} "
                    f"BdPredStd {bd_pred_std.item():.4f} BdPW {bd_pos_weight_mean.item():.4f} "
                    f"BdPWMax {bd_pos_weight_max.item():.4f} BdIoU {bd_iou.item():.4f} BdF1 {bd_f1.item():.4f} "
                    f"BdN {len(lora_preds)} "
                    f"MoEEnt {l_moe_entropy.item():.4f} MoEEntW {moe_entropy_weight:.5f} MoEEntN {moe_entropy_blocks} "
                    + (
                        f"GradNorm {float(last_grad_norm):.4f} "
                        if last_grad_norm is not None else ""
                    )
                    + (
                        f"GrArea {gr_stats['area']:.4f} GrEnt {gr_stats['entropy']:.4f} "
                        f"GrMax {gr_stats['max']:.4f} GrMean {gr_stats['mean']:.4f} "
                        if gr_stats is not None else ""
                    )
                    + (
                        f"SuppFG {support_fg_pixels.float().mean().item():.1f} "
                        if support_fg_pixels is not None else ""
                    )
                    + (
                        f"SuppFGRatio {support_fg_ratio.float().mean().item():.4f} "
                        if support_fg_ratio is not None else ""
                    )
                    + (
                        f"QueryFG {query_fg_pixels.float().mean().item():.1f} "
                        if query_fg_pixels is not None else ""
                    )
                    +
                    f"Epoch Time {epoch_time:.2f}"
                )

        print(f"-----------------------------------------------Epoch {epoch} Test------------------------------------------------")

        train_totals = _sum_across_processes(
            [running_loss, float(len(train_loader)), running_bd_iou, running_bd_f1, float(running_bd_count)],
            device,
            distributed,
        )
        avg_loss = train_totals[0] / max(train_totals[1], 1.0)
        avg_bd_iou = train_totals[2] / max(train_totals[4], 1.0)
        avg_bd_f1 = train_totals[3] / max(train_totals[4], 1.0)

        model.eval()
        metric_meter = FewShotMetricMeter(class_ids=fold_splits[cfg.fold]["test"])
        val_bd_iou_sum = 0.0
        val_bd_f1_sum = 0.0
        val_bd_count = 0
        val_gr_sums = {
            "iou": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "area": 0.0,
            "entropy": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "box_recall": 0.0,
            "pos_hit": 0.0,
            "gr_fg_mean": 0.0,
            "gr_bg_mean": 0.0,
            "score_fg_mean": 0.0,
            "score_bg_mean": 0.0,
            "core_fallback_rate": 0.0,
            "core_area": 0.0,
        }
        val_gr_count = 0
        try:
            with torch.no_grad():
                for batch in val_loader:
                    I_s = batch["I_s"].to(device)
                    M_s = batch["M_s"].to(device)
                    I_q = batch["I_q"].to(device)
                    M_q = batch["M_q"].to(device)
                    valid_q = batch.get("valid_q")
                    valid_q = valid_q.to(device) if valid_q is not None else None
                    class_id = batch["class_id"]

                    out = model(I_s=I_s, M_s=M_s, I_q=I_q)
                    metric_meter.update(out["M_ref"], M_q, class_id, valid_mask=valid_q)
                    gr_metrics = _gr_quality_metrics(out["G_r"], M_q, cfg, valid_mask=valid_q)
                    gr_region_means = _gr_region_means(out["G_r"], out.get("score_gr"), M_q, valid_mask=valid_q)
                    for key in val_gr_sums:
                        if key in gr_metrics:
                            val_gr_sums[key] += gr_metrics[key]
                        elif key in gr_region_means:
                            val_gr_sums[key] += gr_region_means[key]
                    core_fallback = out.get("proto_core_fallback_rate")
                    if core_fallback is not None:
                        val_gr_sums["core_fallback_rate"] += float(core_fallback.detach().float().mean().item())
                    core_area = out.get("proto_core_area")
                    if core_area is not None:
                        val_gr_sums["core_area"] += float(core_area.detach().float().mean().item())
                    val_gr_count += 1
                    val_lora_preds = out.get("B_lora", []) or []
                    if len(val_lora_preds) > 0:
                        val_b_true, val_bd_interp, val_bd_valid = _build_lora_boundary_target(M_q, cfg, valid_mask=valid_q)
                        val_bd_iou, val_bd_f1 = _lora_boundary_metrics(
                            val_lora_preds,
                            val_b_true,
                            val_bd_interp,
                            cfg,
                            valid_mask=val_bd_valid,
                        )
                        val_bd_iou_sum += float(val_bd_iou.item())
                        val_bd_f1_sum += float(val_bd_f1.item())
                        val_bd_count += 1
        finally:
            base_model.set_lora_boundary_forward_enabled(True)

        metric_meter.synchronize_between_processes(device)
        val_totals = _sum_across_processes(
            [val_bd_iou_sum, val_bd_f1_sum, float(val_bd_count)],
            device,
            distributed,
        )
        val_gr_keys = list(val_gr_sums)
        val_gr_totals = _sum_across_processes(
            [val_gr_sums[key] for key in val_gr_keys] + [float(val_gr_count)],
            device,
            distributed,
        )
        val_metrics = metric_meter.compute()
        miou = float(val_metrics["mIoU"])
        fbiou = float(val_metrics["FB-IoU"])
        val_bd_iou = val_totals[0] / max(val_totals[2], 1.0)
        val_bd_f1 = val_totals[1] / max(val_totals[2], 1.0)
        val_bd_count = int(val_totals[2])
        val_gr_count = int(val_gr_totals[-1])
        val_gr = {
            key: val_gr_totals[index] / max(val_gr_totals[-1], 1.0)
            for index, key in enumerate(val_gr_keys)
        }

        epoch_time = time.time() - start_epoch
        total_time = time.time() - start_train
        if is_main_process:
            print(
                f"Epoch {epoch:02d} done. "
                f"Val-mIoU={miou:.4f}, TrainLoss={avg_loss:.4f},  LR={optimizer.param_groups[0]['lr']:.6f}, "
                f"Time={epoch_time:.2f}, Total Time={total_time:.2f}"
            )
            val_bd_iou_str = f"{val_bd_iou:.4f}" if val_bd_count > 0 else "N/A"
            val_bd_f1_str = f"{val_bd_f1:.4f}" if val_bd_count > 0 else "N/A"
            print(
                f"TrainBdIoU={avg_bd_iou:.4f}, TrainBdF1={avg_bd_f1:.4f}, Val-FB-IoU={fbiou:.4f}, ValBdIoU={val_bd_iou_str}, ValBdF1={val_bd_f1_str}, "
            )
            print(f"ValPerClassIoU={val_metrics.get('per_class_iou', {})}")
            proto_module = base_model.prototype_similarity
            alpha_now = float(proto_module.alpha.detach().item())
            beta_now = float(proto_module.beta.detach().item())
            prior_lambda_now = float(proto_module._effective_prior_lambda().detach().item())
            hybrid_lambda_now = float(proto_module._effective_hybrid_lambda().detach().item())
            print(
                f"ProtoParams | Alpha={alpha_now:.4f} Beta={beta_now:.4f} "
                f"PriorLambda={prior_lambda_now:.4f} HybridLambda={hybrid_lambda_now:.4f}"
            )
            print(
                f"ValGr | IoU={val_gr['iou']:.4f} F1={val_gr['f1']:.4f} "
                f"Prec={val_gr['precision']:.4f} Recall={val_gr['recall']:.4f}"
            )
            print(
                f"ValGr | Area={val_gr['area']:.4f} Entropy={val_gr['entropy']:.4f} "
                f"Max={val_gr['max']:.4f} Mean={val_gr['mean']:.4f}"
            )
            print(
                f"ValGrSplit | GrFG={val_gr['gr_fg_mean']:.4f} GrBG={val_gr['gr_bg_mean']:.4f} "
                f"ScoreFG={val_gr['score_fg_mean']:.4f} ScoreBG={val_gr['score_bg_mean']:.4f}"
            )
            print(
                f"ProtoCore | FallbackRate={val_gr['core_fallback_rate']:.4f} "
                f"CoreArea={val_gr['core_area']:.4f}"
            )
            print(
                f"ValPrompt | BoxRecall={val_gr['box_recall']:.4f} PosHit={val_gr['pos_hit']:.4f}"
            )

            ckpt = {
                "epoch": epoch,
                "model": base_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "cfg": cfg.__dict__,
                "method": "ProtoAdapt-SAM/full-v1",
                "val_miou": miou,
                "val_fbiou": fbiou,
                "val_bd_iou": val_bd_iou,
                "val_bd_f1": val_bd_f1,
                "val_gr": val_gr,
                "val_metrics": val_metrics,
            }

            if (miou > best_miou) or (miou == best_miou and fbiou > best_fbiou):
                best_miou = miou
                best_fbiou = fbiou
                torch.save(ckpt, best_path)
                print(
                    f"Saved new best checkpoint: {best_path} "
                    f"(mIoU={best_miou:.4f}, FB-IoU={best_fbiou:.4f})"
                )
        scheduler.step()

    # Restore stdout and close the debug log.
    tee = sys.stdout
    sys.stdout = original_stdout
    if hasattr(tee, "close"):
        tee.close()
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
