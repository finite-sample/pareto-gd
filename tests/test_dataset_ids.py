#!/usr/bin/env python3
"""
Verify the hardcoded OpenML dataset ids in scripts/datasets.py.

Two ids were wrong before this test existed: id 1049 was assigned to both pc4 and
kdd_ipums_la_97-small (so pc4 ran twice and kdd_ipums never ran), and id 50 was
labeled heart-h when it is actually tic-tac-toe.

Requires network access to the OpenML API.
"""

import csv
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import datasets  # noqa: E402

ALL_DATASETS = {**datasets.CC18_BINARY_DATASETS, **datasets.CC18_MULTICLASS_DATASETS}
CC18_SUITE_ID = 99


def _openml(url: str) -> dict:
    return json.load(urllib.request.urlopen(url, timeout=60))


def test_no_duplicate_ids() -> None:
    """Every dataset name must map to a distinct OpenML id."""
    dupes = {
        i: [n for n, v in ALL_DATASETS.items() if v == i]
        for i, c in Counter(ALL_DATASETS.values()).items()
        if c > 1
    }
    assert not dupes, f"ids reused across names: {dupes}"


@pytest.mark.network
@pytest.mark.parametrize("name,dataset_id", sorted(ALL_DATASETS.items()))
def test_id_resolves_to_expected_name(name: str, dataset_id: int) -> None:
    """The id must resolve to the name we filed it under."""
    actual = _openml(f"https://www.openml.org/api/v1/json/data/{dataset_id}")[
        "data_set_description"
    ]["name"]
    assert (
        actual.lower() == name.lower()
    ), f"id {dataset_id} is '{actual}', not '{name}'"


@pytest.mark.network
def test_cc18_membership_is_reported_honestly() -> None:
    """
    The benchmark is not the CC18 suite. This test pins the actual overlap so any
    claim in the manuscript can be checked against a number rather than an assumption.
    """
    cc18 = {
        int(x)
        for x in _openml(f"https://www.openml.org/api/v1/json/study/{CC18_SUITE_ID}")[
            "study"
        ]["data"]["data_id"]
    }

    assert len(cc18) == 72, f"CC18 should have 72 datasets, API returned {len(cc18)}"

    registry = {k.lower(): v for k, v in ALL_DATASETS.items()}
    file = Path(__file__).resolve().parents[1] / "tabs/mlp/results.csv"
    with file.open() as stream:
        names = {row["dataset"].lower() for row in csv.DictReader(stream)}
    archived = {registry[name] for name in names}
    assert len(archived) == 81
    assert len(archived & cc18) == 59
    assert set(registry.values()) - archived == {993}
