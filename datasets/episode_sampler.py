from functools import partial
import random
from typing import Callable, Iterator

import numpy as np
from torch.utils.data import Sampler


class EpisodeSampler(Sampler[int]):
    """Sampler that yields episode indices for episode-based training."""

    def __init__(self, num_episodes: int, shuffle: bool = True, seed: int = 42) -> None:
        self.num_episodes = num_episodes
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Optional hook for epoch-wise deterministic reshuffle."""
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        indices = list(range(self.num_episodes))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(indices)
        return iter(indices)

    def __len__(self) -> int:
        return self.num_episodes


class DistributedEpisodeSampler(EpisodeSampler):
    """Shard deterministic episode indices across DDP processes without padding."""

    def __init__(
        self,
        num_episodes: int,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        if num_replicas <= 0:
            raise ValueError("num_replicas must be positive.")
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank={rank} must be in [0, {num_replicas}).")
        if num_episodes % num_replicas != 0:
            raise ValueError(
                "num_episodes must be divisible by num_replicas so DDP does not repeat episodes. "
                f"Got num_episodes={num_episodes}, num_replicas={num_replicas}."
            )
        super().__init__(num_episodes=num_episodes, shuffle=shuffle, seed=seed)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.num_samples = num_episodes // num_replicas

    def __iter__(self) -> Iterator[int]:
        indices = list(range(self.num_episodes))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(indices)
        return iter(indices[self.rank::self.num_replicas])

    def __len__(self) -> int:
        return self.num_samples


def _worker_init_fn(worker_id: int, base_seed: int) -> None:
    seed = int(base_seed) + int(worker_id)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def build_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """
    Build DataLoader worker_init_fn for reproducible worker RNG.

    Usage:
      worker_init_fn = build_worker_init_fn(cfg.seed)
      DataLoader(..., worker_init_fn=worker_init_fn)
    """
    return partial(_worker_init_fn, base_seed=int(base_seed))
