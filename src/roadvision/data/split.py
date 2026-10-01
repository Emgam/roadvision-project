"""Leakage-safe, reproducible train/val/test split.

Images are first joined into groups that must never be separated:

1. blocks of ``block_size`` consecutive image IDs within a country. Vehicle-mounted
   cameras capture sequences, so neighbouring IDs are likely neighbouring road sections;
2. byte-identical images (same MD5);
3. near-duplicates: 64-bit dHash codes within ``near_duplicate_max_distance`` bits,
   merged closest-first as long as the group stays within ``max_group_size`` images.

Groups are then assigned greedily to the split that most needs what they contain, so each
split receives its share of every country's images and of every class's objects.

Every ordering decision uses SHA-256 of ``seed`` and image names, never a random number
generator, so the split is identical on every machine, OS and NumPy version.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

SPLITS = ("train", "val", "test")
_TRAILING_NUMBER = re.compile(r"(\d+)$")
_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class SplitItem:
    country: str
    stem: str
    md5: str
    dhash: str  # 16 hex characters
    class_counts: tuple[int, ...]  # objects per class id

    @property
    def n_objects(self) -> int:
        return sum(self.class_counts)


@dataclass
class GroupingStats:
    groups: int = 0
    largest_group: int = 0
    exact_duplicate_sets: int = 0
    near_duplicate_pairs: int = 0
    near_duplicate_links_merged: int = 0
    near_duplicate_links_skipped: int = 0  # would have exceeded max_group_size
    group_size_histogram: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers
def stable_key(seed: int, text: str) -> str:
    """Deterministic pseudo-random sort key, identical on every platform."""
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def id_order(stem: str) -> tuple[int, str]:
    """Sort key: trailing number first (``Japan_000010`` after ``Japan_000009``)."""
    match = _TRAILING_NUMBER.search(stem)
    return (int(match.group(1)) if match else -1, stem)


def popcount(values: np.ndarray) -> np.ndarray:
    """Number of set bits of each uint64 (NumPy >= 2 has it built in)."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    return popcount_lut(values)


def popcount_lut(values: np.ndarray) -> np.ndarray:
    as_bytes = np.ascontiguousarray(values, dtype=np.uint64).view(np.uint8)
    return _POPCOUNT8[as_bytes.reshape(*values.shape, 8)].sum(axis=-1, dtype=np.uint8)


def hashes_to_array(hex_hashes: Sequence[str]) -> np.ndarray:
    return np.array([int(h, 16) for h in hex_hashes], dtype=np.uint64)


def near_duplicate_pairs(hashes: np.ndarray, max_distance: int, chunk: int = 512) -> np.ndarray:
    """All pairs within `max_distance` bits: an ``(k, 3)`` array of ``(i, j, distance)``.

    ``i < j``; rows are sorted by distance, then i, then j.
    """
    n = len(hashes)
    found: list[np.ndarray] = []
    for start in range(0, n, chunk):
        block = hashes[start : start + chunk]
        distances = popcount(block[:, None] ^ hashes[None, :])
        rows, cols = np.nonzero(distances <= max_distance)
        rows_global = rows + start
        keep = cols > rows_global
        if keep.any():
            found.append(
                np.stack(
                    [rows_global[keep], cols[keep], distances[rows[keep], cols[keep]]], axis=1
                ).astype(np.int64)
            )
    if not found:
        return np.zeros((0, 3), dtype=np.int64)
    pairs = np.concatenate(found)
    order = np.lexsort((pairs[:, 1], pairs[:, 0], pairs[:, 2]))
    return pairs[order]


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, a: int, b: int, max_size: int | None = None) -> bool | None:
        """Join the groups of a and b. None: already joined; False: refused by `max_size`."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return None
        if max_size is not None and self.size[ra] + self.size[rb] > max_size:
            return False
        if (self.size[ra], -ra) < (self.size[rb], -rb):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


# --------------------------------------------------------------------------- grouping
def _country_orders(items: Sequence[SplitItem]) -> dict[str, list[int]]:
    by_country: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        by_country[item.country].append(index)
    return {
        country: sorted(indices, key=lambda i: id_order(items[i].stem))
        for country, indices in by_country.items()
    }


def build_groups(
    items: Sequence[SplitItem],
    block_size: int,
    near_duplicate_max_distance: int | None,
    max_group_size: int,
) -> tuple[list[str], GroupingStats, dict[str, np.ndarray]]:
    """Group images that must stay together.

    Returns ``(group_of_item, stats, near_duplicate_pairs_by_country)``. A group is named
    after its first member in ID order (e.g. ``Japan_000011``), which makes the result
    independent of the order of `items`.
    """
    uf = UnionFind(len(items))
    orders = _country_orders(items)
    stats = GroupingStats()

    for ordered in orders.values():  # 1. blocks of consecutive IDs
        for position in range(len(ordered)):
            block_start = ordered[position - position % block_size]
            uf.union(block_start, ordered[position])

    by_md5: dict[str, list[int]] = defaultdict(list)  # 2. byte-identical images
    for index, item in enumerate(items):
        if item.md5:
            by_md5[item.md5].append(index)
    for members in by_md5.values():
        if len(members) > 1:
            stats.exact_duplicate_sets += 1
            for member in members[1:]:
                uf.union(members[0], member)

    pairs_by_country: dict[str, np.ndarray] = {}
    if near_duplicate_max_distance is not None:  # 3. near-duplicates, closest first
        for country, ordered in orders.items():
            local = near_duplicate_pairs(
                hashes_to_array([items[i].dhash for i in ordered]), near_duplicate_max_distance
            )
            pairs = local.copy()
            if len(local):
                index_map = np.array(ordered, dtype=np.int64)
                pairs[:, 0], pairs[:, 1] = index_map[local[:, 0]], index_map[local[:, 1]]
            pairs_by_country[country] = pairs
            stats.near_duplicate_pairs += len(pairs)
            for i, j, _ in pairs:
                outcome = uf.union(int(i), int(j), max_group_size)
                if outcome is True:
                    stats.near_duplicate_links_merged += 1
                elif outcome is False:
                    stats.near_duplicate_links_skipped += 1

    roots = [uf.find(i) for i in range(len(items))]
    first_member: dict[int, int] = {}
    for ordered in orders.values():
        for index in ordered:
            first_member.setdefault(roots[index], index)
    group_of = [items[first_member[root]].stem for root in roots]

    sizes = Counter(group_of)
    stats.groups = len(sizes)
    stats.largest_group = max(sizes.values(), default=0)
    histogram = Counter(_size_bucket(n) for n in sizes.values())
    stats.group_size_histogram = {k: histogram[k] for k in _BUCKETS if histogram[k]}
    return group_of, stats, pairs_by_country


_BUCKETS = ("1", "2-5", "6-10", "11-20", "21-50", ">50")


def _size_bucket(n: int) -> str:
    for limit, label in ((1, "1"), (5, "2-5"), (10, "6-10"), (20, "11-20"), (50, "21-50")):
        if n <= limit:
            return label
    return ">50"


# --------------------------------------------------------------------------- assignment
def assign_splits(
    items: Sequence[SplitItem],
    group_of: Sequence[str],
    ratios: Mapping[str, float],
    seed: int,
    countries: Sequence[str],
    num_classes: int,
) -> list[str]:
    """Assign every group to a split, balancing images per country and objects per class.

    Groups are visited from largest to smallest (ties in seeded hash order). Each goes to
    the split whose relative shortfall, weighted by what the group contains, is largest.
    """
    splits = list(ratios)
    country_index = {c: k for k, c in enumerate(countries)}
    dims = len(countries) + num_classes

    vectors: dict[str, np.ndarray] = {}
    for item, group in zip(items, group_of, strict=True):
        vector = vectors.setdefault(group, np.zeros(dims))
        vector[country_index[item.country]] += 1
        vector[len(countries) :] += item.class_counts

    total = np.sum(list(vectors.values()), axis=0) if vectors else np.zeros(dims)
    weights = np.divide(1.0, total, out=np.zeros(dims), where=total > 0)
    targets = np.array([ratios[s] * total for s in splits])
    current = np.zeros_like(targets)

    order = sorted(
        vectors, key=lambda g: (-vectors[g][: len(countries)].sum(), stable_key(seed, g))
    )
    split_of_group: dict[str, str] = {}
    for group in order:
        vector = vectors[group]
        shortfall = (targets - current) / np.maximum(targets, 1e-9)
        scores = shortfall @ (vector * weights)
        chosen = int(np.argmax(scores))  # ties go to the first split listed
        current[chosen] += vector
        split_of_group[group] = splits[chosen]
    return [split_of_group[group] for group in group_of]


# --------------------------------------------------------------------------- audits
def leakage_audit(
    items: Sequence[SplitItem],
    split_of: Sequence[str],
    group_of: Sequence[str],
    pairs_by_country: Mapping[str, np.ndarray],
) -> dict[str, int]:
    """Count the ways information could still leak between splits (all should be 0)."""
    groups_split: dict[str, set[str]] = defaultdict(set)
    for group, split in zip(group_of, split_of, strict=True):
        groups_split[group].add(split)
    md5_split: dict[str, set[str]] = defaultdict(set)
    for item, split in zip(items, split_of, strict=True):
        if item.md5:
            md5_split[item.md5].add(split)
    crossing_pairs = sum(
        int(split_of[int(i)] != split_of[int(j)])
        for pairs in pairs_by_country.values()
        for i, j, _ in pairs
    )
    return {
        "groups_spanning_splits": sum(len(s) > 1 for s in groups_split.values()),
        "identical_images_spanning_splits": sum(len(s) > 1 for s in md5_split.values()),
        "near_duplicate_pairs_spanning_splits": crossing_pairs,
    }


def combine_pairs(pairs_by_country: Mapping[str, np.ndarray]) -> np.ndarray:
    """All near-duplicate pairs of all countries, sorted by distance, then indices."""
    arrays = [pairs for pairs in pairs_by_country.values() if len(pairs)]
    if not arrays:
        return np.zeros((0, 3), dtype=np.int64)
    pairs = np.concatenate(arrays)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0], pairs[:, 2]))]


def pairs_by_distance(pairs: np.ndarray, split_of: Sequence[str]) -> dict[str, dict[str, int]]:
    """For each dHash distance: candidate pairs, and how many of them span two splits."""
    result: dict[str, dict[str, int]] = {}
    for distance in sorted({int(d) for d in pairs[:, 2]}):
        rows = pairs[pairs[:, 2] == distance]
        spanning = sum(int(split_of[int(i)] != split_of[int(j)]) for i, j, _ in rows)
        result[str(distance)] = {"pairs": len(rows), "spanning_splits": spanning}
    return result


SEQUENCE_RATIO = 0.8  # neighbours this much closer than distant IDs => capture order


def sequence_similarity(items: Sequence[SplitItem]) -> dict[str, dict[str, float | bool]]:
    """Mean dHash distance of neighbouring IDs vs IDs half a country apart.

    If neighbours are much closer than distant IDs, the numbering follows the capture
    sequence, which is the justification for grouping consecutive IDs into blocks.
    """
    result: dict[str, dict[str, float | bool]] = {}
    for country, ordered in _country_orders(items).items():
        if len(ordered) < 4:
            continue
        hashes = hashes_to_array([items[i].dhash for i in ordered])
        neighbours = popcount(hashes[1:] ^ hashes[:-1])
        distant = popcount(hashes ^ np.roll(hashes, len(hashes) // 2))
        near, far = float(neighbours.mean()), float(distant.mean())
        result[country] = {
            "neighbouring_ids": round(near, 2),
            "distant_ids": round(far, 2),
            "follows_capture_order": near < SEQUENCE_RATIO * far,
        }
    return result
