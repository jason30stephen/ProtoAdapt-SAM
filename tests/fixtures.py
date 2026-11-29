"""Small deterministic image datasets and a small SAM for CPU regression tests."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn


def make_data(root: Path):
    from datasets.isaid_fewshot import FOLD_SPLITS
    y, x = np.indices((96, 96))
    lists = {}
    for cid in range(1, 16):
        entries = []
        for i in range(6 + cid % 2):
            name = f"class{cid}_{i}"
            mask = np.zeros((96, 96), dtype=np.uint8)
            mask[8 + i:88, 8:88 - i] = cid
            mask[:2, :2] = 255
            rgb = np.stack([(x * 3 + i) % 256, (y * 2 + cid) % 256, (x + y + 2 * i) % 256], -1).astype(np.uint8)
            for subset in ("train", "val"):
                for folder, suffix, arr in (("images", ".png", rgb), ("semantic_png", "_instance_color_RGB.png", mask)):
                    p = root / "isaid" / subset / folder / (name + suffix)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(arr).save(p)
            entries.append((name + ".png", name + "_instance_color_RGB.png"))
        lists[cid] = entries
    for fold, groups in FOLD_SPLITS.items():
        for mode, key in (("train", "train"), ("val", "test")):
            p = root / "isaid_lists" / mode / f"sub_class_file_list_{fold}.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(repr({c: lists[c] for c in groups[key]}))


def data_config(root: Path, dataset="isaid", fold=0, shot=1):
    from config import Config
    cfg = Config(dataset=dataset, fold=fold, k_shot=shot, image_size=64, num_workers=0,
                 data_root=str(root / "isaid"), fss_list_root=str(root / "isaid_lists"))
    # Reference versions expose support identities through an opt-in metadata flag.
    if hasattr(cfg, 'use_lora_adaptation'):
        cfg._analysis_include_metadata = True
    return cfg


def small_sam(checkpoint=None):
    from segment_anything.modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer
    return Sam(
        image_encoder=ImageEncoderViT(
            img_size=64, patch_size=16, embed_dim=32, depth=32, num_heads=4,
            mlp_ratio=2, out_chans=256, qkv_bias=True, use_rel_pos=True,
            window_size=3, global_attn_indexes=(7, 15, 23, 31),
        ),
        prompt_encoder=PromptEncoder(embed_dim=256, image_embedding_size=(4, 4), input_image_size=(64, 64), mask_in_chans=16),
        mask_decoder=MaskDecoder(num_multimask_outputs=3, transformer=TwoWayTransformer(
            depth=2, embedding_dim=256, mlp_dim=512, num_heads=8),
            transformer_dim=256, iou_head_depth=3, iou_head_hidden_dim=256),
        pixel_mean=[123.675, 116.28, 103.53], pixel_std=[58.395, 57.12, 57.375],
    )


def offline_model(cfg):
    from unittest.mock import patch
    import segment_anything
    import models.resnet_encoder as encoder
    from models import FewShotSAM
    original = encoder.resnet50
    with patch.dict(segment_anything.sam_model_registry, {'vit_h': small_sam}), \
         patch.object(encoder, 'resnet50', side_effect=lambda weights: original(weights=None)):
        return FewShotSAM(cfg)
