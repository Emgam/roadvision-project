"""Leakage-safe grouping and balanced split assignment."""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest

from roadvision.data.split import (
    SPLITS,
    SplitItem,
    UnionFind,
    assign_splits,
    build_groups,
    combine_pairs,
    hashes_to_array,
    id_order,
    leakage_audit,
    near_duplicate_pairs,
    pairs_by_distance,
    popcount,
    popcount_lut,
    sequence_similarity,
)

RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
COUNTRIES = ["Japan", "Norway", "India"]


def make_items(per_country: int = 1500, seed: int = 0) -> list[SplitItem]:
    """Unrelated random hashes, clustered class counts, 40% background images."""
    rng = np.random.default_rng(seed)
    items = []
    for country in COUNTRIES:
        for i in range(per_country):
            counts = (
                (0, 0, 0, 0)
                if rng.random() < 0.4
                else tuple(int(c) for c in rng.poisson([1.2, 0.5, 0.4, 0.2]))
            )
            dhash = f"{int(rng.integers(0, 2**63)) | (int(rng.integers(0, 2)) << 63):016x}"
            items.append(
                SplitItem(country, f"{country}_{i + 1:06d}", f"md5-{country}-{i}", dhash, counts)
            )
    return items


def split_items(
    items: list[SplitItem], block: int = 10, seed: int = 42
) -> tuple[list[str], list[str]]:
    group_of, _, _ = build_groups(items, block, 4, 50)
    return group_of, assign_splits(items, group_of, RATIOS, seed, COUNTRIES, 4)


# --------------------------------------------------------------------------- helpers
def test_id_order_sorts_numerically() -> None:
    stems = ["Japan_000010", "Japan_000009", "Japan_000100"]
    assert sorted(stems, key=id_order) == ["Japan_000009", "Japan_000010", "Japan_000100"]


def test_popcount_matches_lookup_table() -> None:
    values = hashes_to_array(
        ["0000000000000000", "ffffffffffffffff", "8000000000000001", "0f0f0f0f0f0f0f0f"]
    )
    assert popcount(values).tolist() == [0, 64, 2, 32]
    assert popcount_lut(values).tolist() == [0, 64, 2, 32]


def test_near_duplicate_pairs_match_brute_force() -> None:
    rng = random.Random(1)
    base = rng.getrandbits(64)
    values = [base ^ (1 << rng.randrange(64)) ^ (1 << rng.randrange(64)) for _ in range(40)]
    values += [rng.getrandbits(64) for _ in range(40)]
    hashes = np.array(values, dtype=np.uint64)
    got = {(int(i), int(j), int(d)) for i, j, d in near_duplicate_pairs(hashes, 4, chunk=7)}
    expected = {
        (i, j, (values[i] ^ values[j]).bit_count())
        for i in range(len(values))
        for j in range(i + 1, len(values))
        if (values[i] ^ values[j]).bit_count() <= 4
    }
    assert got == expected and got


def test_union_find_respects_the_size_cap() -> None:
    uf = UnionFind(4)
    assert uf.union(0, 1) is True
    assert uf.union(0, 1) is None  # already together
    assert uf.union(2, 3) is True
    assert uf.union(1, 3, max_size=3) is False
    assert uf.find(0) != uf.find(2)


# --------------------------------------------------------------------------- grouping
def test_consecutive_ids_form_blocks() -> None:
    items = make_items(30)
    group_of, stats, _ = build_groups(items, 10, None, 50)
    by_stem = dict(zip((i.stem for i in items), group_of, strict=True))
    assert by_stem["Japan_000001"] == by_stem["Japan_000010"] == "Japan_000001"
    assert by_stem["Japan_000011"] == "Japan_000011"
    assert stats.groups == 9 and stats.largest_group == 10


def test_identical_images_are_grouped_across_blocks() -> None:
    items = make_items(30)
    items[25] = SplitItem("Japan", items[25].stem, items[2].md5, items[25].dhash, (1, 0, 0, 0))
    group_of, stats, _ = build_groups(items, 10, None, 50)
    assert group_of[25] == group_of[2]
    assert stats.exact_duplicate_sets == 1


def test_near_duplicates_are_merged_closest_first_within_the_cap() -> None:
    base = 0x0123456789ABCDEF
    items = [
        SplitItem("Japan", f"Japan_{i:06d}", f"m{i}", f"{base ^ (1 << i):016x}", (1, 0, 0, 0))
        for i in range(12)
    ]  # every pair differs by exactly 2 bits
    group_of, stats, pairs = build_groups(items, 1, 2, 5)
    sizes = Counter(group_of)
    assert max(sizes.values()) == 5  # capped
    assert stats.near_duplicate_pairs == 66
    assert stats.near_duplicate_links_skipped > 0
    assert len(pairs["Japan"]) == 66


def test_unrelated_images_are_not_merged() -> None:
    items = make_items(200)
    _, stats, _ = build_groups(items, 1, 4, 50)
    assert stats.near_duplicate_links_merged == 0
    assert stats.groups == len(items)


def test_grouping_ignores_input_order() -> None:
    items = make_items(100)
    shuffled = items[:]
    random.Random(3).shuffle(shuffled)
    a = dict(zip((i.stem for i in items), build_groups(items, 10, 4, 50)[0], strict=True))
    b = dict(zip((i.stem for i in shuffled), build_groups(shuffled, 10, 4, 50)[0], strict=True))
    assert a == b


# --------------------------------------------------------------------------- assignment
def test_every_country_and_class_gets_its_share() -> None:
    items = make_items()
    _, split_of = split_items(items)
    for country in COUNTRIES:
        counts = Counter(
            s for item, s in zip(items, split_of, strict=True) if item.country == country
        )
        total = sum(counts.values())
        for split, ratio in RATIOS.items():
            assert abs(counts[split] / total - ratio) < 0.015, (country, split)
    for k in range(4):
        objects = Counter()
        for item, split in zip(items, split_of, strict=True):
            objects[split] += item.class_counts[k]
        total = sum(objects.values())
        for split, ratio in RATIOS.items():
            assert abs(objects[split] / total - ratio) < 0.02, (k, split)


def test_groups_and_duplicates_never_span_splits() -> None:
    items = make_items(300)
    items[250] = SplitItem("Japan", items[250].stem, items[5].md5, items[250].dhash, (0, 1, 0, 0))
    group_of, _, pairs = build_groups(items, 10, 4, 50)
    split_of = assign_splits(items, group_of, RATIOS, 42, COUNTRIES, 4)
    audit = leakage_audit(items, split_of, group_of, pairs)
    assert audit["groups_spanning_splits"] == 0
    assert audit["identical_images_spanning_splits"] == 0
    assert split_of[250] == split_of[5]


def test_split_is_reproducible_and_independent_of_input_order() -> None:
    items = make_items(400)
    _, first = split_items(items)
    _, again = split_items(items)
    assert first == again
    shuffled = items[:]
    random.Random(7).shuffle(shuffled)
    _, reordered = split_items(shuffled)
    assert dict(zip((i.stem for i in shuffled), reordered, strict=True)) == dict(
        zip((i.stem for i in items), first, strict=True)
    )


def test_another_seed_gives_another_split() -> None:
    items = make_items(400)
    _, a = split_items(items, seed=1)
    _, b = split_items(items, seed=2)
    assert a != b
    assert Counter(a) == pytest.approx(Counter(b), abs=15)  # both still balanced


def test_all_splits_are_used() -> None:
    _, split_of = split_items(make_items(200))
    assert set(split_of) == set(SPLITS)


def test_sequence_similarity_detects_capture_order() -> None:
    rng = random.Random(5)
    value, items = rng.getrandbits(64), []
    for i in range(200):
        value ^= 1 << rng.randrange(64)  # neighbours differ by one bit
        items.append(SplitItem("Japan", f"Japan_{i:06d}", f"m{i}", f"{value:016x}", (0, 0, 0, 0)))
    result = sequence_similarity(items)["Japan"]
    assert result["neighbouring_ids"] <= 1.0 < 10 < result["distant_ids"]
    assert result["follows_capture_order"] is True


def test_shuffled_ids_are_detected_as_not_in_capture_order() -> None:
    rng = random.Random(6)
    value, frames = rng.getrandbits(64), []
    for _ in range(200):
        value ^= 1 << rng.randrange(64)
        frames.append(value)
    ids = list(range(200))
    rng.shuffle(ids)  # like RDD2022: IDs unrelated to the capture sequence
    items = [
        SplitItem("Japan", f"Japan_{ids[k]:06d}", f"m{k}", f"{frames[k]:016x}", (0, 0, 0, 0))
        for k in range(200)
    ]
    assert sequence_similarity(items)["Japan"]["follows_capture_order"] is False


def test_pairs_are_combined_and_counted_by_distance() -> None:
    pairs = {
        "Japan": np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int64),
        "Norway": np.array([[4, 5, 2]], dtype=np.int64),
    }
    combined = combine_pairs(pairs)
    assert combined.tolist() == [[2, 3, 0], [0, 1, 2], [4, 5, 2]]
    split_of = ["train", "val", "test", "test", "train", "train"]
    assert pairs_by_distance(combined, split_of) == {
        "0": {"pairs": 1, "spanning_splits": 0},
        "2": {"pairs": 2, "spanning_splits": 1},
    }
    assert combine_pairs({}).shape == (0, 3)


def test_content_grouping_keeps_shuffled_sequences_together() -> None:
    """The RDD2022 situation: near-identical frames with unrelated IDs end up together."""
    rng = random.Random(8)
    items = []
    ids = list(range(300))
    rng.shuffle(ids)
    for k in range(300):
        if k % 6 == 0:  # a new road segment every 6 frames
            value = rng.getrandbits(64)
        else:
            value ^= 1 << rng.randrange(64)
        items.append(
            SplitItem("Japan", f"Japan_{ids[k]:06d}", f"m{k}", f"{value:016x}", (1, 0, 0, 0))
        )
    group_of, _, pairs = build_groups(items, 1, 4, 100)
    split_of = assign_splits(items, group_of, RATIOS, 42, ["Japan"], 4)
    assert (
        leakage_audit(items, split_of, group_of, pairs)["near_duplicate_pairs_spanning_splits"] == 0
    )
