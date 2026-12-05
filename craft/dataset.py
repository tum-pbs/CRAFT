"""Flower Datasets loading and the original CRAFT image transformations."""

from functools import lru_cache
from itertools import chain
from typing import Mapping

from datasets import Dataset, DatasetDict
from flwr_datasets import FederatedDataset
from flwr_datasets.preprocessor import Merger
from torch.utils.data import DataLoader
from torchvision import transforms

from .partition import TRAIN_FRACTION, CraftPartitioner, FemnistPartitioner

# The CIFAR-10 row map and FEMNIST writer draw depend on these dataset revisions.
DATASETS = {
    "cifar10": ("uoft-cs/cifar10", "0b2714987fa478483af9968de7c934580d0bb9a2"),
    "cifar100": ("uoft-cs/cifar100", "aadb3af77e9048adbea6b47c21a81e47dd092ae5"),
    "femnist": ("flwrlabs/femnist", "df739a2b09df2b5cc1ec93107659b9a9a8566487"),
}
NORMALIZATION = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "femnist": ((0.1307,), (0.3081,)),
}


def _merge_cifar10(splits: DatasetDict) -> DatasetDict:
    """Combine the CIFAR-10 splits using the original torchvision sample order."""
    merged = Merger({"pool": ("train", "test")})(splits)
    # Each original torchvision training batch is a contiguous block of
    # 10,000 rows in the pinned Hub revision. The test block is unchanged.
    batch_order = (4, 2, 1, 0, 3, 5)
    rows = chain.from_iterable(
        range(batch * 10_000, (batch + 1) * 10_000) for batch in batch_order
    )
    merged["pool"] = merged["pool"].select(list(rows))
    return merged


def _merge_cifar100(splits: DatasetDict) -> DatasetDict:
    """Pool CIFAR-100 in torchvision order and expose its fine labels."""
    merged = Merger({"pool": ("train", "test")})(splits)
    merged["pool"] = merged["pool"].rename_column("fine_label", "label")
    return merged


def federation(cfg: Mapping, count: int) -> FederatedDataset:
    """Resolve the same dataset and partition settings in every Flower process."""
    return _federation(
        str(cfg["dataset"]),
        count,
        float(cfg["alpha"]),
        int(cfg["seed"]),
        str(cfg["partition"]),
        bool(cfg["balance"]),
        str(cfg["dataset-root"]),
        int(cfg["femnist-min-samples"]),
        int(cfg["femnist-max-samples"]),
    )


@lru_cache(maxsize=1)
def _federation(
    name: str,
    count: int,
    alpha: float,
    seed: int,
    partition: str,
    balance: bool,
    cache_dir: str,
    minimum: int,
    maximum: int,
) -> FederatedDataset:
    """Load a pinned Hub dataset lazily and reuse its partitions within a worker."""
    dataset, revision = DATASETS[name]
    if name == "femnist":
        # The seeded writer draw depends on the original FEMNIST row order.
        return FederatedDataset(
            dataset=dataset,
            revision=revision,
            partitioners={"train": FemnistPartitioner(count, seed, minimum, maximum)},
            shuffle=False,
            cache_dir=cache_dir or None,
        )

    classes = 10 if name == "cifar10" else 100
    return FederatedDataset(
        dataset=dataset,
        revision=revision,
        partitioners={
            "pool": CraftPartitioner(count, alpha, seed, classes, partition, balance)
        },
        preprocessor=_merge_cifar10 if name == "cifar10" else _merge_cifar100,
        shuffle=False,
        cache_dir=cache_dir or None,
    )


def loader(
    fds: FederatedDataset,
    name: str,
    partition_id: int,
    batch_size: int,
    *,
    train: bool,
) -> DataLoader:
    """Read one side of the client's ordered 80/20 split."""
    femnist = name == "femnist"
    pool = fds.load_partition(partition_id, "train" if femnist else "pool")
    boundary = int(TRAIN_FRACTION * len(pool))
    indices = range(boundary) if train else range(boundary, len(pool))
    return _loader(pool.select(indices), name, batch_size, augment=train, shuffle=train)


def training_loss_loader(fds: FederatedDataset, name: str) -> DataLoader:
    """Pool only the training prefixes, in the same order as the legacy loss."""
    split = "train" if name == "femnist" else "pool"
    partitioner = fds.partitioners[split]
    if not isinstance(partitioner, (CraftPartitioner, FemnistPartitioner)):
        raise TypeError("Expected a CRAFT partitioner.")
    if partitioner.indices is None:
        # Loading any partition materializes the ordered indices for all clients.
        fds.load_partition(0, split)
    rows = chain.from_iterable(
        group[: int(TRAIN_FRACTION * len(group))] for group in partitioner.indices
    )
    train_pool = fds.load_split(split).select(list(rows))
    return _loader(train_pool, name, 1000, augment=True, shuffle=False)


def _loader(
    data: Dataset, name: str, batch_size: int, *, augment: bool, shuffle: bool
) -> DataLoader:

    # Only the CIFAR-10 protocol uses stochastic crop and flip.
    operations = []
    if augment and name == "cifar10":
        operations.extend(
            [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        )
    transform = transforms.Compose(
        [*operations, transforms.ToTensor(), transforms.Normalize(*NORMALIZATION[name])]
    )
    image_key, label_key, mode = (
        ("image", "character", "L") if name == "femnist" else ("img", "label", "RGB")
    )

    def process(batch):
        # Expose the same two fields for both datasets.
        return {
            "image": [transform(image.convert(mode)) for image in batch[image_key]],
            "label": batch[label_key],
        }

    return DataLoader(
        data.with_transform(process),
        batch_size=batch_size or len(data),
        shuffle=shuffle,
    )
