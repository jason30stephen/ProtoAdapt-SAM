from .episode_sampler import DistributedEpisodeSampler, EpisodeSampler
from .isaid_fewshot import FOLD_SPLITS as ISAID_FOLD_SPLITS
from .isaid_fewshot import iSAIDFewShotDataset


def dataset_name(cfg) -> str:
    return str(getattr(cfg, "dataset", "isaid")).lower()


def get_fold_splits(dataset: str):
    name = str(dataset).lower()
    if name == "isaid":
        return ISAID_FOLD_SPLITS
    raise ValueError(f"Unsupported dataset={dataset!r}; expected 'isaid'.")


def build_fewshot_dataset(cfg, split: str, episodes: int, seed: int):
    name = dataset_name(cfg)
    if name == "isaid":
        return iSAIDFewShotDataset(cfg=cfg, split=split, episodes=episodes, seed=seed)
    raise ValueError(f"Unsupported dataset={name!r}; expected 'isaid'.")


__all__ = [
    "EpisodeSampler",
    "DistributedEpisodeSampler",
    "ISAID_FOLD_SPLITS",
    "iSAIDFewShotDataset",
    "build_fewshot_dataset",
    "dataset_name",
    "get_fold_splits",
]
