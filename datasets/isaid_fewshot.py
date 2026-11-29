import ast
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from config import Config

MIN_CLASS_AREA_PIXELS = 2 * 32 * 32
STRICT_TRAIN_NO_TEST_CLASS = True
IGNORE_INDEX = 255
FG_PRESERVE_MIN_RATIO = 0.70
FG_PRESERVE_MIN_PIXELS = 64
FG_PRESERVE_MAX_RETRY = 30
MIN_FEATURE_FG_PIXELS = 2

# Dataset classes / iSAID 前景类别，类别 id 为 1..15，背景为 0。
CLASS_NAMES: List[str] = [
    "ship",
    "storage tank",
    "baseball diamond",
    "tennis court",
    "basketball court",
    "ground track field",
    "bridge",
    "large vehicle",
    "small vehicle",
    "helicopter",
    "swimming pool",
    "roundabout",
    "soccer ball field",
    "plane",
    "harbor",
]

CLASS_NAME_TO_ID: Dict[str, int] = {name: idx + 1 for idx, name in enumerate(CLASS_NAMES)}
CLASS_ID_TO_NAME: Dict[int, str] = {idx + 1: name for idx, name in enumerate(CLASS_NAMES)}

# Few-shot protocol / 标准 iSAID-5i 三折划分，沿用 DMNet split 编号。
FOLD_SPLITS: Dict[int, Dict[str, List[int]]] = {
    0: {
        "train": [6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        "test": [1, 2, 3, 4, 5],
    },
    1: {
        "train": [1, 2, 3, 4, 5, 11, 12, 13, 14, 15],
        "test": [6, 7, 8, 9, 10],
    },
    2: {
        "train": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "test": [11, 12, 13, 14, 15],
    },
}


class iSAIDFewShotDataset(Dataset):
    """
    Episode-based iSAID few-shot dataset.

    Returns per item:
      I_s: [K, 3, H, W]
      M_s: [K, 1, H, W]
      I_q: [3, H, W]
      M_q: [1, H, W]
      class_id: int
    """

    def __init__(
        self,
        cfg: Config,
        split: str = "train",
        episodes: int = 1000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        assert split in {"train", "val", "test"}

        self.cfg = cfg
        self.split = split
        self.episodes = episodes
        self.base_seed = seed
        self.epoch = 0

        self.data_root = Path(cfg.data_root)
        self.image_size = cfg.image_size
        self.k_shot = cfg.k_shot
        self.eval_subset = getattr(cfg, "eval_subset", "train")

        # Strict class protocol from config fold split.
        self.train_class_ids = set(FOLD_SPLITS[cfg.fold]["train"])
        self.test_class_ids = set(FOLD_SPLITS[cfg.fold]["test"])
        self.allowed_class_ids = self.train_class_ids if split == "train" else self.test_class_ids

        # Train-only light augmentation config.
        self.enable_train_aug = split == "train"
        self.rrc_scale = (0.8, 1.0)
        self.rrc_ratio = (0.9, 1.1)
        self.max_aug_retry = FG_PRESERVE_MAX_RETRY
        self.min_fg_pixels = FG_PRESERVE_MIN_PIXELS
        self._warned_void_pixels = False

        # class_id -> List[(image_name, mask_name)]
        self.class_to_images: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
        self.query_items: List[Tuple[str, str, List[int]]] = []
        self.epoch_query_indices: List[int] = []
        self.eval_query_indices_by_class: Dict[int, List[int]] = {}
        self.eval_episode_specs: List[Tuple[int, int]] = []

        self.image_dir: Path
        self.mask_dir: Path

        if split == "train":
            self._build_train_index()
        else:
            self._build_eval_index()

        self._rebuild_valid_classes()
        if self.split == "train":
            self._sample_epoch_query_indices()
        else:
            self._build_eval_episode_specs()
        if not self.valid_classes:
            raise RuntimeError(
                f"No valid classes found for split={split}, fold={cfg.fold}, "
                f"k_shot={self.k_shot}, allowed={sorted(self.allowed_class_ids)}"
            )
        print(
            f"[iSAIDFewShotDataset] split={self.split} eval_subset={self.eval_subset} "
            f"valid_classes={self.valid_classes}"
        )
        for cid in self.valid_classes:
            print(f"[iSAIDFewShotDataset] class={cid} samples={len(self.class_to_images[cid])}")
        if self.split != "train":
            episode_counts: Dict[int, int] = defaultdict(int)
            for _, cid in self.eval_episode_specs:
                episode_counts[int(cid)] += 1
            print(
                "[iSAIDFewShotDataset] eval_episode_class_counts="
                f"{dict(sorted(episode_counts.items()))}"
            )

    def __len__(self) -> int:
        return self.episodes

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if self.split == "train":
            self._sample_epoch_query_indices()

    def _sample_epoch_query_indices(self) -> None:
        if not self.query_items:
            self.epoch_query_indices = []
            return

        rng = random.Random(self.base_seed + 3000000 + int(self.epoch))
        query_indices = list(range(len(self.query_items)))
        if self.episodes <= len(query_indices):
            self.epoch_query_indices = rng.sample(query_indices, k=int(self.episodes))
        else:
            self.epoch_query_indices = [
                rng.randrange(len(query_indices)) for _ in range(int(self.episodes))
            ]

    def _build_query_indices_by_class(self) -> Dict[int, List[int]]:
        query_indices_by_class: Dict[int, List[int]] = {cid: [] for cid in self.valid_classes}
        for query_idx, (_, _, class_ids) in enumerate(self.query_items):
            for cid in class_ids:
                if cid in query_indices_by_class:
                    query_indices_by_class[cid].append(query_idx)
        return {
            cid: query_indices
            for cid, query_indices in query_indices_by_class.items()
            if query_indices
        }

    def _build_eval_episode_specs(self) -> None:
        self.eval_query_indices_by_class = self._build_query_indices_by_class()
        eval_classes = [
            cid for cid in self.valid_classes if cid in self.eval_query_indices_by_class
        ]
        if not eval_classes:
            self.eval_episode_specs = []
            return

        shuffled_by_class: Dict[int, List[int]] = {}
        for cid in eval_classes:
            query_indices = list(self.eval_query_indices_by_class[cid])
            rng = random.Random(self.base_seed + 4000000 + int(cid))
            rng.shuffle(query_indices)
            shuffled_by_class[cid] = query_indices

        self.eval_episode_specs = []
        for episode_idx in range(int(self.episodes)):
            class_id = eval_classes[episode_idx % len(eval_classes)]
            class_query_indices = shuffled_by_class[class_id]
            query_pos = (episode_idx // len(eval_classes)) % len(class_query_indices)
            self.eval_episode_specs.append((class_query_indices[query_pos], class_id))



    def _load_fss_sub_class_file_list(self, mode: str) -> Dict[int, List[Tuple[str, str]]]:
        root = Path(getattr(self.cfg, "fss_list_root", "datasets/iSAID/fss_list"))
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[1] / root
        path = root / mode / f"sub_class_file_list_{self.cfg.fold}.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"Fixed fss list not found: {path}. "
                "Use the bundled lists or set --fss-list-root to their directory."
            )
        raw = ast.literal_eval(path.read_text(encoding="utf-8"))
        parsed: Dict[int, List[Tuple[str, str]]] = {}
        for cid, items in raw.items():
            parsed[int(cid)] = [
                (Path(image_path).name, Path(mask_path).name)
                for image_path, mask_path in items
            ]
        return parsed

    def _check_void_pixels(self, class_map_np: np.ndarray, mask_name: str) -> np.ndarray:
        if IGNORE_INDEX != 255:
            return class_map_np
        if np.any(class_map_np == 255):
            if not self._warned_void_pixels:
                print(
                    f"[iSAIDFewShotDataset] WARNING: found 255 void pixels in {mask_name}; "
                    "converting them to background because valid-mask training is disabled."
                )
                self._warned_void_pixels = True
            class_map_np = class_map_np.copy()
            class_map_np[class_map_np == 255] = 0
        return class_map_np

    def _class_area(self, mask_name: str, class_id: int) -> int:
        arr = np.asarray(Image.open(self.mask_dir / mask_name).convert("L"), dtype=np.uint8)
        arr = self._check_void_pixels(arr, mask_name)
        return int((arr == int(class_id)).sum())

    def _mask_contains_test_class(self, mask_name: str) -> bool:
        arr = np.asarray(Image.open(self.mask_dir / mask_name).convert("L"), dtype=np.uint8)
        arr = self._check_void_pixels(arr, mask_name)
        labels = set(int(v) for v in np.unique(arr).tolist())
        return bool(labels.intersection(self.test_class_ids))

    def _build_index_from_fss_list(self, mode: str, allowed_class_ids: set[int]) -> None:
        fss = self._load_fss_sub_class_file_list(mode)
        for cid in sorted(allowed_class_ids):
            for image_name, mask_name in fss.get(int(cid), []):
                if self.split == "train" and STRICT_TRAIN_NO_TEST_CLASS and self._mask_contains_test_class(mask_name):
                    continue
                if self._class_area(mask_name, int(cid)) < MIN_CLASS_AREA_PIXELS:
                    continue
                item = (image_name, mask_name)
                self.class_to_images[int(cid)].append(item)
                self.query_items.append((image_name, mask_name, [int(cid)]))

    def _build_train_index(self) -> None:
        self.image_dir = self.data_root / "train" / "images"
        self.mask_dir = self.data_root / "train" / "semantic_png"

        self._build_index_from_fss_list("train", self.train_class_ids)
        return


    def _build_eval_index(self) -> None:
        # Eval classes follow fold test ids; evaluation source subset is configurable.
        subset = self.eval_subset
        if subset not in {"train", "val"}:
            raise ValueError(f"Unsupported eval_subset={subset}, expected one of ['train', 'val']")
        if subset != "val":
            raise ValueError(
                "use_fss_list_protocol=True requires eval_subset='val' for iSAID fixed fss lists. "
                "Use eval_subset='val' with the fixed lists."
            )
        self.image_dir = self.data_root / subset / "images"
        self.mask_dir = self.data_root / subset / "semantic_png"

        self._build_index_from_fss_list("val", self.test_class_ids)
        return


    def _rebuild_valid_classes(self) -> None:
        # Keep only classes that can sample K support + 1 query without replacement.
        self.valid_classes = [
            cid
            for cid in sorted(self.allowed_class_ids)
            if cid in self.class_to_images and len(self.class_to_images[cid]) >= (self.k_shot + 1)
        ]
        valid_class_set = set(self.valid_classes)
        self.query_items = [
            (image_name, mask_name, [cid for cid in class_ids if cid in valid_class_set])
            for image_name, mask_name, class_ids in self.query_items
            if any(cid in valid_class_set for cid in class_ids)
        ]


    def _joint_random_resized_crop(
        self,
        image: Image.Image,
        mask: Image.Image,
        rng: random.Random,
    ) -> Tuple[Image.Image, Image.Image]:
        w, h = image.size
        area = float(w * h)

        scale = rng.uniform(self.rrc_scale[0], self.rrc_scale[1])
        ratio = rng.uniform(self.rrc_ratio[0], self.rrc_ratio[1])
        target_area = area * scale
        crop_w = max(1, int(round((target_area * ratio) ** 0.5)))
        crop_h = max(1, int(round((target_area / ratio) ** 0.5)))

        crop_w = min(crop_w, w)
        crop_h = min(crop_h, h)

        left = rng.randint(0, w - crop_w) if crop_w < w else 0
        top = rng.randint(0, h - crop_h) if crop_h < h else 0

        box = (left, top, left + crop_w, top + crop_h)
        image = image.crop(box)
        mask = mask.crop(box)
        return image, mask

    def _joint_transform(
        self,
        image: Image.Image,
        mask: Image.Image,
        rng: random.Random,
        train_aug: bool,
    ) -> Tuple[Image.Image, Image.Image]:
        if train_aug:
            image, mask = self._joint_random_resized_crop(image, mask, rng)

            if rng.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

            if rng.random() < 0.5:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        return image, mask

    def _mask_has_feature_fg(self, mask: Image.Image) -> bool:
        arr = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
        t = torch.from_numpy(arr)[None, None]
        feat_size = max(1, int(self.image_size) // 32)
        pooled = F.interpolate(t, size=(feat_size, feat_size), mode="area")
        return int((pooled[0, 0] > 0.0).sum().item()) >= MIN_FEATURE_FG_PIXELS

    def _to_image_tensor(self, image: Image.Image) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W]

    def _to_mask_tensor(self, mask: Image.Image) -> torch.Tensor:
        arr = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
        return torch.from_numpy(arr).unsqueeze(0).contiguous()  # [1, H, W]

    def _load_pair(
        self,
        image_name: str,
        mask_name: str,
        class_id: int,
        rng: random.Random,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_dir / image_name
        mask_path = self.mask_dir / mask_name
        try:
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
        except (OSError, ValueError) as exc:
            raise OSError(
                f"Failed to open iSAID image: {image_path} "
                f"(split={self.split}, class_id={class_id})"
            ) from exc
        try:
            with Image.open(mask_path) as mask_file:
                class_map = mask_file.convert("L")
        except (OSError, ValueError) as exc:
            raise OSError(
                f"Failed to open iSAID mask: {mask_path} "
                f"(split={self.split}, class_id={class_id})"
            ) from exc
        class_map_np = np.asarray(class_map, dtype=np.uint8)
        class_map_np = self._check_void_pixels(class_map_np, mask_name)
        binary_np = (class_map_np == class_id).astype(np.uint8) * 255
        binary = Image.fromarray(binary_np, mode="L")

        # Keep foreground after train augmentation when possible.
        if self.enable_train_aug:
            raw_fg = int((binary_np > 0).sum())
            min_keep = max(
                FG_PRESERVE_MIN_PIXELS,
                int(raw_fg * FG_PRESERVE_MIN_RATIO),
            )
            for _ in range(self.max_aug_retry):
                aug_img, aug_mask = self._joint_transform(image, binary, rng, train_aug=True)
                fg_pixels = int((np.asarray(aug_mask, dtype=np.uint8) > 0).sum())
                if fg_pixels >= min_keep and self._mask_has_feature_fg(aug_mask):
                    return self._to_image_tensor(aug_img), self._to_mask_tensor(aug_mask)

        image, binary = self._joint_transform(image, binary, rng, train_aug=False)
        return self._to_image_tensor(image), self._to_mask_tensor(binary)

    def _episode_rng(self, index: int) -> random.Random:
        # Deterministic per-episode RNG for reproducible episodic sampling.
        split_offset = {"train": 0, "val": 1000000, "test": 2000000}[self.split]
        if self.split == "train":
            return random.Random(
                self.base_seed
                + split_offset
                + int(self.epoch) * int(self.episodes)
                + int(index)
            )
        return random.Random(self.base_seed + split_offset + int(index))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rng = self._episode_rng(index)

        if not self.valid_classes:
            raise RuntimeError(
                f"No valid classes to sample for split={self.split}. "
                f"Need at least k_shot+1={self.k_shot + 1} samples per class."
            )
        if not self.query_items:
            raise RuntimeError(f"No valid query images to sample for split={self.split}.")

        if self.split == "train":
            if not self.epoch_query_indices:
                self._sample_epoch_query_indices()
            query_index = self.epoch_query_indices[int(index) % len(self.epoch_query_indices)]
        else:
            if not self.eval_episode_specs:
                self._build_eval_episode_specs()
            query_index, class_id = self.eval_episode_specs[int(index) % len(self.eval_episode_specs)]

        query_image_name, query_mask_name, query_class_ids = self.query_items[query_index]
        query_item = (query_image_name, query_mask_name)

        if self.split == "train":
            candidate_classes = list(query_class_ids)
            rng.shuffle(candidate_classes)
        else:
            candidate_classes = [int(class_id)]
        class_id = None
        support_items = None
        for candidate_class in candidate_classes:
            candidates = [
                item
                for item in self.class_to_images.get(candidate_class, [])
                if item != query_item
            ]
            if len(candidates) < self.k_shot:
                continue
            support_items = rng.sample(candidates, k=self.k_shot)
            class_id = candidate_class
            break

        if support_items is None or class_id is None:
            raise RuntimeError(
                f"Failed to sample support for query-driven episode. "
                f"split={self.split}, query={query_mask_name}, classes={query_class_ids}"
            )

        support_images = []
        support_masks = []

        for image_name, mask_name in support_items:
            img_t, msk_t = self._load_pair(image_name, mask_name, class_id, rng)
            support_images.append(img_t)
            support_masks.append(msk_t)

        query_image, query_mask = self._load_pair(query_image_name, query_mask_name, class_id, rng)

        I_s = torch.stack(support_images, dim=0)  # [K, 3, H, W]
        M_s = torch.stack(support_masks, dim=0)  # [K, 1, H, W]
        support_fg_pixels = torch.tensor(
            [float(mask.sum().item()) for mask in support_masks],
            dtype=torch.float32,
        )
        query_fg_pixels = torch.tensor(float(query_mask.sum().item()), dtype=torch.float32)

        # ===== DEBUG CHECK（只用于开发阶段）=====
        assert I_s.shape[2:] == M_s.shape[2:], \
            f"Support image/mask size mismatch: {I_s.shape} vs {M_s.shape}"

        assert query_image.shape[1:] == query_mask.shape[1:], \
            f"Query image/mask size mismatch: {query_image.shape} vs {query_mask.shape}"
        # =======================================

        episode = {
            "I_s": I_s,
            "M_s": M_s,
            "I_q": query_image,
            "M_q": query_mask,
            "class_id": torch.tensor(class_id, dtype=torch.long),
            "support_fg_pixels": support_fg_pixels,
            "query_fg_pixels": query_fg_pixels,
            "query_name": query_image_name,
            "query_mask_name": query_mask_name,
            "support_names": [image_name for image_name, _ in support_items],
        }
        return episode
