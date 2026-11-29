import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR in sys.path:
    sys.path.remove(PROJECT_ROOT_STR)
sys.path.insert(0, PROJECT_ROOT_STR)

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
from datasets import EpisodeSampler, build_fewshot_dataset, dataset_name, get_fold_splits
from datasets.episode_sampler import build_worker_init_fn
from models import FewShotSAM
from models.fewshot_sam import validate_checkpoint_model
from utils.metrics import FewShotMetricMeter


class _FilteredTee:
    """Write everything to a log file, only selected lines to terminal."""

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
        if s.startswith("Checkpoint:"):
            return True
        if s.startswith("Eval config"):
            return True
        if s.startswith("Eval episodes"):
            return True
        if s.startswith("Eval report saved:"):
            return True
        if s.startswith("Episode identities exported:"):
            return True
        if s.startswith("Explicit "):
            return True
        if s.startswith("Fold ") and "mIoU" in s:
            return True
        if s.startswith("Fold ") and "test_class_ids" in s:
            return True
        if s.startswith("Fold ") and "evaluated_class_ids" in s:
            return True
        if s.startswith("Fold ") and "Classwise IoU" in s:
            return True
        if s.startswith("Fold ") and "episode_class_counts" in s:
            return True
        if s.startswith("Mean ") and "mIoU" in s:
            return True
        if s.startswith("Shot:"):
            return True
        if s.startswith("Checkpoint template:"):
            return True
        return False

    def write(self, data: str) -> int:
        self._fh.write(data)
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line_out = line + "\n"
            if self._keep_in_terminal(line_out):
                try:
                    self.terminal.write(line_out)
                except Exception:
                    pass
        return len(data)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _apply_checkpoint_cfg(cfg: Config, checkpoint: dict, runtime_overrides: dict) -> bool:
    """Validate model/task metadata; never inject saved paths or removed options."""
    saved = checkpoint.get("cfg") if isinstance(checkpoint, dict) else None
    if not isinstance(saved, dict):
        return False
    for key in ("dataset", "fold", "k_shot"):
        requested = runtime_overrides.get(key, getattr(cfg, key))
        value = saved.get(key, requested)
        if value != requested:
            raise ValueError(f"Checkpoint {key}={value!r}, evaluation requested {requested!r}")
    validate_checkpoint_model(saved)
    return True


def parse_args() -> argparse.Namespace:
    defaults = Config()

    parser = argparse.ArgumentParser("Few-shot evaluation")
    parser.add_argument("--config", type=str, default="config", help="Training/runtime config module (default: config)")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--checkpoint-template", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=getattr(defaults, "dataset", "isaid"), choices=["isaid"])
    parser.add_argument("--data-root", type=str, default=defaults.data_root)
    parser.add_argument("--sam-checkpoint", type=str, default=defaults.sam_checkpoint)
    parser.add_argument("--fold", type=int, default=defaults.fold, choices=[0, 1, 2, 3])
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--k-shot", type=int, default=defaults.k_shot, choices=[1, 5])
    parser.add_argument("--episodes", type=int, default=defaults.test_episodes_per_fold)
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--eval-subset", type=str, default=defaults.eval_subset, choices=["train", "val"])
    parser.add_argument("--fss-list-root", type=str, default=defaults.fss_list_root)
    parser.add_argument(
        "--eval-output-dir",
        type=str,
        default=None,
        help="Optional diagnostic output directory: debug logs and results.json are written here instead of next to the checkpoint.",
    )
    parser.add_argument(
        "--episode-identity-export",
        type=str,
        default=None,
        help="Optional JSON path exporting the ordered fold/episode/class/query/support identities actually evaluated.",
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", type=str, default=defaults.device)
    return parser.parse_args()


def test_one_fold(
    cfg: Config,
    checkpoint_path: str,
    export_identities: bool = False,
):
    device = build_device(cfg.device)
    # Load on CPU first; the model is moved to the selected device after construction.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    loaded_cfg = _apply_checkpoint_cfg(cfg, checkpoint, {})
    ds_name = dataset_name(cfg)
    fold_splits = get_fold_splits(ds_name)
    if cfg.fold not in fold_splits:
        raise ValueError(f"Unsupported fold={cfg.fold} for dataset={ds_name}")
    set_seed(cfg.seed)
    print(f"Eval config: {cfg}; checkpoint_metadata={loaded_cfg}")
    loader_generator = torch.Generator().manual_seed(cfg.seed)
    test_ds = build_fewshot_dataset(cfg, split="test", episodes=cfg.test_episodes_per_fold, seed=cfg.seed)
    print(f"Eval episodes: requested={cfg.test_episodes_per_fold}, actual={len(test_ds)}")
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size,
        sampler=EpisodeSampler(len(test_ds), shuffle=False, seed=cfg.seed),
        num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), drop_last=False,
        worker_init_fn=build_worker_init_fn(cfg.seed), generator=loader_generator,
    )
    model = FewShotSAM(cfg).to(device)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    missing = sorted(set(model.state_dict()) - set(state))
    unexpected = sorted(set(state) - set(model.state_dict()))
    print(f"[load_state_dict] missing={missing}, unexpected={unexpected}, strict=True")
    if missing or unexpected:
        raise RuntimeError("Checkpoint keys do not match the full model; refusing partial load.")
    model.load_state_dict(state, strict=True)
    model.eval()
    meter = FewShotMetricMeter(class_ids=fold_splits[cfg.fold]["test"])
    counts = defaultdict(int)
    records = []
    evaluated_count = 0
    with torch.no_grad():
        for batch in test_loader:
            valid = batch.get("valid_q")
            valid = valid.to(device) if valid is not None else None
            out = model(I_s=batch["I_s"].to(device), M_s=batch["M_s"].to(device), I_q=batch["I_q"].to(device))
            meter.update(out["M_ref"], batch["M_q"].to(device), batch["class_id"], valid_mask=valid)
            for b, cid in enumerate(batch["class_id"].tolist()):
                counts[int(cid)] += 1
                if export_identities:
                    supports = batch.get("support_names", [])
                    records.append({
                        "fold": cfg.fold, "episode_id": evaluated_count + b,
                        "class_id": int(cid), "query_name": str(batch["query_name"][b]),
                        "support_names": [str(supports[k][b]) for k in range(len(supports))],
                    })
            evaluated_count += int(batch["I_q"].shape[0])
    metrics = meter.compute()
    metrics.update(
        fold=cfg.fold, shot=cfg.k_shot, checkpoint=checkpoint_path,
        test_class_ids=fold_splits[cfg.fold]["test"], episode_count=evaluated_count,
        evaluated_class_counts=dict(sorted(counts.items())),
        protocol={
            "eval_subset": cfg.eval_subset, "seed": cfg.seed,
            "requested_episodes": cfg.test_episodes_per_fold, "dataset_length": len(test_ds),
            "query_sampling": "class_balanced",
            "support_sampling": "uniform",
            "final_segmentation_loss": "bce_dice",
        },
    )
    if export_identities:
        metrics["episode_identities"] = records
    return metrics


def config_from_args(args) -> Config:
    cfg = Config()
    for key in cfg.__dict__:
        if hasattr(args, key):
            setattr(cfg, key, getattr(args, key))
    cfg.test_episodes_per_fold = args.episodes
    return cfg


def test_all_folds(cfg: Config, checkpoint_template: str, export_identities: bool = False):
    from dataclasses import replace
    results = [
        test_one_fold(replace(cfg, fold=fold), checkpoint_template.format(fold=fold), export_identities)
        for fold in sorted(get_fold_splits(cfg.dataset))
    ]
    return results, {
        key: sum(item[key] for item in results) / len(results)
        for key in ("mIoU", "FB-IoU")
    }


def _debug_log_path_from_args(args: argparse.Namespace) -> Optional[Path]:
    if args.all_folds:
        if not args.checkpoint_template:
            return None
        example_path = Path(args.checkpoint_template.format(fold=0))
        log_name = f"{example_path.stem}_all_folds_test_debug.txt"
    else:
        if not args.checkpoint:
            return None
        example_path = Path(args.checkpoint)
        log_name = f"{example_path.stem}_test_debug.txt"
    directory = Path(args.eval_output_dir) if getattr(args, "eval_output_dir", None) else example_path.parent
    return directory / log_name


def _diagnostic_output_targets(args: argparse.Namespace, debug_log_path: Optional[Path]) -> List[Path]:
    """Files this invocation will create when diagnostic output options are enabled."""
    targets: List[Path] = []
    if getattr(args, "eval_output_dir", None):
        if debug_log_path is not None:
            targets.append(debug_log_path)
        targets.append(Path(args.eval_output_dir) / "results.json")
    if getattr(args, "episode_identity_export", None):
        targets.append(Path(args.episode_identity_export))
    return targets


def _check_diagnostic_targets(targets: List[Path], alias_only: Optional[List[Path]] = None) -> None:
    """Reject colliding outputs and non-fresh diagnostic targets before anything is opened."""
    # alias_only paths (e.g. the legacy appendable log) join alias detection but not freshness checks.
    alias_paths = list(targets) + list(alias_only or [])
    resolved = [path.resolve() for path in alias_paths]
    for i in range(len(alias_paths)):
        for j in range(i + 1, len(alias_paths)):
            if resolved[i] == resolved[j]:
                raise ValueError(
                    f"Diagnostic output targets resolve to the same file: "
                    f"{alias_paths[i]} and {alias_paths[j]}. Choose distinct fresh output paths."
                )
    for target in targets:
        if target.exists() or target.is_symlink():
            raise FileExistsError(
                f"Diagnostic output target already exists: {target}. "
                "Choose a fresh output path; existing diagnostic outputs are never "
                "overwritten, appended to, deleted, or renamed."
            )


def _fold_report_entry(result: dict) -> dict:
    keys = (
        "fold", "mIoU", "FB-IoU", "per_class_iou", "evaluated_class_ids", "test_class_ids",
        "episode_count", "evaluated_class_counts", "checkpoint", "protocol",
    )
    return {key: result[key] for key in keys if key in result}


def _write_eval_outputs(args: argparse.Namespace, fold_results: list, mean_metrics: Optional[dict]) -> None:
    if args.eval_output_dir:
        output_dir = Path(args.eval_output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "dataset": args.dataset,
            "k_shot": args.k_shot,
            "seed": args.seed,
            "eval_subset": args.eval_subset,
            "requested_episodes": args.episodes,
            "folds": [_fold_report_entry(result) for result in fold_results],
        }
        if mean_metrics is not None:
            report["mean"] = mean_metrics
        report_path = output_dir / "results.json"
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"Eval report saved: {report_path}")
    if args.episode_identity_export:
        records = []
        for result in fold_results:
            records.extend(result.get("episode_identities", []))
        export_path = Path(args.episode_identity_export)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": args.dataset,
            "k_shot": args.k_shot,
            "seed": args.seed,
            "episode_count": len(records),
            "episodes": records,
        }
        with export_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        print(f"Episode identities exported: {export_path} ({len(records)} episodes)")


def main() -> None:
    args = parse_args()
    debug_log_path = _debug_log_path_from_args(args)
    targets = _diagnostic_output_targets(args, debug_log_path)
    # In export-only mode the legacy log stays appendable but is still a separate output role,
    # so it joins alias detection even when its path equals the export path.
    alias_only = []
    if debug_log_path is not None and not getattr(args, "eval_output_dir", None):
        alias_only.append(debug_log_path)
    _check_diagnostic_targets(targets, alias_only=alias_only)
    original_stdout = sys.stdout
    if debug_log_path is not None:
        debug_log_path.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = _FilteredTee(original_stdout, debug_log_path)
    try:
        print(f"Shot: {args.k_shot}")

        if args.all_folds:
            if not args.checkpoint_template:
                raise ValueError(
                    "--all-folds requires --checkpoint-template, "
                    "for example: checkpoints/fold{fold}/best.pth"
                )
            print(f"Checkpoint template: {args.checkpoint_template}")
            fold_results, mean_metrics = test_all_folds(config_from_args(args), args.checkpoint_template, bool(args.episode_identity_export))

            for result in fold_results:
                print(
                    f"Fold {result['fold']} | mIoU={result['mIoU']:.4f} | "
                    f"FB-IoU={result['FB-IoU']:.4f}"
                )
                print(f"Fold {result['fold']} | test_class_ids={result['test_class_ids']}")
                print(f"Fold {result['fold']} | evaluated_class_ids={result['evaluated_class_ids']}")
                print(f"Fold {result['fold']} | episode_class_counts={result.get('evaluated_class_counts', {})}")
                per_class_strs = []
                for cid in result['evaluated_class_ids']:
                    iou = result['per_class_iou'].get(cid)
                    iou_str = f"{iou*100:.2f}" if iou is not None else "N/A"
                    per_class_strs.append(f"C{cid}: {iou_str}")
                print(f"Fold {result['fold']} | Classwise IoU: " + " | ".join(per_class_strs))

            print(
                f"Mean   | mIoU={mean_metrics['mIoU']:.4f} | "
                f"FB-IoU={mean_metrics['FB-IoU']:.4f}"
            )
            _write_eval_outputs(args, fold_results, mean_metrics)
        else:
            if not args.checkpoint:
                raise ValueError("--checkpoint is required for single-fold evaluation")
            print(f"Checkpoint: {args.checkpoint}")
            result = test_one_fold(config_from_args(args), args.checkpoint, bool(args.episode_identity_export))

            print(
                f"Fold {result['fold']} | mIoU={result['mIoU']:.4f} | "
                f"FB-IoU={result['FB-IoU']:.4f}"
            )
            print(f"Fold {result['fold']} | test_class_ids={result['test_class_ids']}")
            print(f"Fold {result['fold']} | episode_class_counts={result.get('evaluated_class_counts', {})}")

            # Print classwise IoU beautifully
            per_class_strs = []
            for cid in result['evaluated_class_ids']:
                iou = result['per_class_iou'].get(cid)
                iou_str = f"{iou*100:.2f}" if iou is not None else "N/A"
                per_class_strs.append(f"C{cid}: {iou_str}")
            print(f"Fold {result['fold']} | Classwise IoU: " + " | ".join(per_class_strs))
            _write_eval_outputs(args, [result], None)
            
    finally:
        if debug_log_path is not None:
            tee = sys.stdout
            sys.stdout = original_stdout
            if hasattr(tee, "close"):
                tee.close()


if __name__ == "__main__":
    main()
