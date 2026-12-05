"""Flower Datasets partitioners for the published CRAFT data protocol."""

from collections import defaultdict
from typing import cast

import numpy as np
from datasets import Dataset
from flwr_datasets.partitioner import Partitioner

IndexGroups = list[list[int]]
TRAIN_FRACTION = 0.8
MIN_CIFAR_SAMPLES = 20


def _split_iid_indices(labels, num_clients, rng):
    """Partition data indices with an IID strategy."""
    indices = np.arange(len(labels))
    # Shuffle once globally, then split evenly so each client receives a random IID slice.
    rng.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    return {i: np.array(splits[i], dtype=np.int64) for i in range(num_clients)}


def _split_dirichlet_indices(
    labels,
    num_clients,
    num_classes,
    alpha,
    rng,
    balance=True,
    max_retry=200,
):
    """Partition data indices with a Dirichlet distribution for non-IID heterogeneity."""
    min_size = 0
    num_samples = len(labels)
    # In balanced mode, aim for at least one sample per class when feasible.
    raw_min_target = num_classes if balance else 1
    max_feasible_target = num_samples // max(1, int(num_clients))
    min_target = min(raw_min_target, max_feasible_target)
    if min_target < raw_min_target:
        print(
            "[Dirichlet][Warn] Requested minimum per-client samples is infeasible; "
            f"clamped from {raw_min_target} to {min_target}."
        )

    max_retry = max(1, int(max_retry))
    attempts = 0
    best_idx_batch = None
    best_min_size = -1

    while min_size < min_target and attempts < max_retry:
        attempts += 1
        idx_batch = [[] for _ in range(num_clients)]

        for k in range(num_classes):
            idx_k = np.where(labels == k)[0]
            rng.shuffle(idx_k)

            # Dirichlet alpha controls label skew; smaller values concentrate a class.
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))

            if balance:
                # Downweight clients that already exceed the average target size.
                proportions = np.array(
                    [
                        p * (len(idx_j) < num_samples / num_clients)
                        for p, idx_j in zip(proportions, idx_batch)
                    ]
                )
                prop_sum = proportions.sum()
                if prop_sum > 0:
                    proportions = proportions / prop_sum
                else:
                    proportions = np.repeat(1.0 / num_clients, num_clients)

            split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]

            idx_split = np.split(idx_k, split_points)

            idx_batch = [
                idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, idx_split)
            ]

        min_size = min(len(idx_j) for idx_j in idx_batch)
        if min_size > best_min_size:
            best_min_size = min_size
            best_idx_batch = [idx_j.copy() for idx_j in idx_batch]

    if min_size < min_target:
        if best_idx_batch is not None:
            idx_batch = best_idx_batch
            min_size = best_min_size

        if min_target > 0:
            idx_dict = {
                i: np.array(idx_batch[i], dtype=np.int64) for i in range(num_clients)
            }
            idx_dict = _enforce_min_total_samples_per_client(
                idx_dict,
                min_total=min_target,
                rng=rng,
            )
            idx_batch = [idx_dict[i].tolist() for i in range(num_clients)]

    if balance:
        target = num_samples // num_clients
        # Trim oversized clients first; trimmed samples are redistributed to small clients.
        extras = []
        for i in range(num_clients):
            idxs = idx_batch[i]
            if len(idxs) > target:
                rng.shuffle(idxs)
                extras.extend(idxs[target:])
                idx_batch[i] = idxs[:target]

        rng.shuffle(extras)

        for i in range(num_clients):
            need = target - len(idx_batch[i])
            if need > 0:
                take = extras[:need]
                idx_batch[i] = idx_batch[i] + take
                extras = extras[need:]

        for i in range(num_clients):
            if not extras:
                break
            idx_batch[i] = idx_batch[i] + [extras.pop()]

    return {i: np.array(idx_batch[i], dtype=np.int64) for i in range(num_clients)}


def _enforce_min_total_samples_per_client(client_indices, min_total, rng):
    """Enforce a hard lower bound on total samples per client."""
    min_total = int(min_total)
    if min_total <= 0:
        return {k: np.asarray(v, dtype=np.int64) for k, v in client_indices.items()}

    client_ids = sorted(client_indices.keys())
    m = len(client_ids)

    buckets = {}
    total_samples = 0
    for cid in client_ids:
        arr = np.asarray(client_indices[cid], dtype=np.int64).copy()
        rng.shuffle(arr)
        buckets[cid] = arr.tolist()
        total_samples += len(arr)

    required = m * min_total
    if total_samples < required:
        raise ValueError(
            "Hard constraint infeasible: total samples "
            f"{total_samples} < num_clients * min_total ({m} * {min_total} = {required})."
        )

    deficits = [cid for cid in client_ids if len(buckets[cid]) < min_total]
    for cid in deficits:
        need = min_total - len(buckets[cid])
        while need > 0:
            # Always draw from the largest legal donor to preserve the lower bound globally.
            donor = None
            donor_size = -1
            for d in client_ids:
                size_d = len(buckets[d])
                if size_d > min_total and size_d > donor_size:
                    donor = d
                    donor_size = size_d

            if donor is None:
                raise RuntimeError(
                    "Failed to satisfy hard min_total constraint despite sufficient "
                    "global sample count."
                )

            movable = len(buckets[donor]) - min_total
            take = min(need, movable)
            moved = buckets[donor][-take:]
            buckets[donor] = buckets[donor][:-take]
            buckets[cid].extend(moved)
            need -= take

    return {cid: np.asarray(buckets[cid], dtype=np.int64) for cid in client_ids}


class CraftPartitioner(Partitioner):
    """Expose the original CRAFT Dirichlet split through Flower Datasets."""

    def __init__(
        self,
        count: int,
        alpha: float,
        seed: int,
        classes: int,
        partition: str,
        balance: bool,
    ) -> None:
        super().__init__()
        self.count = count
        self.alpha = alpha
        self.seed = seed
        self.classes = classes
        self.partition = partition
        self.balance = balance
        self.indices: IndexGroups | None = None

    @property
    def num_partitions(self) -> int:
        """Return the number of logical client partitions."""
        return self.count

    def load_partition(self, partition_id: int) -> Dataset:
        """Load a client partition with the local training prefix first."""
        if self.indices is None:
            labels = np.asarray(self.dataset["label"])
            if self.count * MIN_CIFAR_SAMPLES > len(labels):
                raise ValueError("Too many clients for the CIFAR 20-sample minimum.")
            rng = np.random.default_rng(self.seed)
            if self.partition == "iid":
                groups = _split_iid_indices(labels, self.count, rng)
            else:
                groups = _split_dirichlet_indices(
                    labels,
                    self.count,
                    self.classes,
                    self.alpha,
                    rng,
                    balance=self.balance,
                )
            # Keep the original minimum-size repair and subsequent holdout shuffle.
            groups = _enforce_min_total_samples_per_client(
                groups, MIN_CIFAR_SAMPLES, rng
            )
            self.indices = []
            for rows in groups.values():
                rng.shuffle(rows)
                self.indices.append(rows.tolist())
        return self.dataset.select(self.indices[partition_id])


class FemnistPartitioner(Partitioner):
    """Select naturally partitioned writers using the author's seeded protocol."""

    def __init__(self, count: int, seed: int, minimum: int, maximum: int) -> None:
        super().__init__()
        self.count = count
        self.seed = seed
        self.minimum = minimum
        self.maximum = maximum
        self.indices: IndexGroups | None = None

    @property
    def num_partitions(self) -> int:
        """Return the number of selected writers."""
        return self.count

    def load_partition(self, partition_id: int) -> Dataset:
        """Load one writer with the local training prefix first."""
        if self.indices is None:
            writers: dict[str, list[int]] = defaultdict(list)
            for index, writer in enumerate(self.dataset["writer_id"]):
                writers[writer].append(index)
            # Dataset order determines the seeded writer draw in the author code.
            eligible = [
                writer
                for writer, rows in writers.items()
                if self.minimum <= len(rows) <= self.maximum
            ]
            if self.count > len(eligible):
                raise ValueError(f"FEMNIST has only {len(eligible)} eligible writers.")
            selected = cast(
                np.ndarray,
                np.random.default_rng(self.seed).choice(
                    eligible, self.count, replace=False
                ),
            )
            groups = [writers[writer] for writer in selected.tolist()]
            if min(map(len, groups)) < 2:
                raise ValueError("A selected FEMNIST writer has no local holdout.")
            # Writer selection and local shuffling use independent seeded streams.
            rng = np.random.default_rng(self.seed)
            for rows in groups:
                rng.shuffle(rows)
            self.indices = groups
        return self.dataset.select(self.indices[partition_id])
