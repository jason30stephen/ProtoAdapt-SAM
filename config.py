"""Training and runtime settings for the full ProtoAdapt-SAM model."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # Dataset/task and portable paths. Relative data paths use the working directory.
    dataset: str = 'isaid'
    data_root: str = 'data/iSAID'
    sam_checkpoint: str = 'sam_vit_h.pth'
    fold: int = 0
    k_shot: int = 1
    image_size: int = 512
    fss_list_root: str = 'datasets/iSAID/fss_list'
    # Episode counts and per-process batching (default: one GPU).
    train_episodes_per_epoch: int = 1000
    val_episodes: int = 1000
    test_episodes_per_fold: int = 1000
    batch_size: int = 4
    accumulation_steps: int = 1
    # Optimization: learning-rate warmup and entropy duration are independent.
    lr: float = 8e-05
    weight_decay: float = 0.0008
    max_epochs: int = 50
    warmup_epochs: int = 10
    LAMBDA_LORA_BD: float = 0.01
    lora_bd_start_epoch: int = 10
    lora_bd_warmup_epochs: int = 10
    moe_entropy_lambda: float = 0.001
    moe_entropy_target: float = 0.5
    moe_entropy_warmup_epochs: int = 30
    # Runtime and output controls.
    device: str = 'cuda'
    save_dir: str = 'checkpoints'
    exp_tag: str = 'resnet50_baseline'
    seed: int = 42
    deterministic: bool = False
    benchmark: bool = False
    num_workers: int = 0
    eval_subset: str = 'val'
    init_loss_weight: float = 0.2
    grad_clip_norm: float = 1.0

    def ensure_dirs(self) -> None:
        Path(self.save_dir).mkdir(parents=True, exist_ok=True)


cfg = Config()
