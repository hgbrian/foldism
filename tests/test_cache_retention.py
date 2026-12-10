"""Unit tests for bounded result ZIP cache retention."""

from __future__ import annotations

import os
from pathlib import Path

from backends.cache_retention import prune_result_zips


def _touch_zip(path: Path, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    os.utime(path, (mtime, mtime))
    return path


def test_prunes_oldest_zips_above_cap_and_protects_non_results(tmp_path: Path) -> None:
    now = 10_000.0
    # Create 4 old result ZIPs across new & existing backends
    z1 = _touch_zip(tmp_path / "protenix2" / "0000000000000001.zip", now - 4000)
    z2 = _touch_zip(tmp_path / "platofold" / "0000000000000002.zip", now - 3000)
    z3 = _touch_zip(tmp_path / "esmfold2" / "0000000000000003.zip", now - 2000)
    z4 = _touch_zip(tmp_path / "mol1" / "0000000000000004.zip", now - 1000)
    # Non-result files (MSAs, non-canonical names) must never be touched
    msa = _touch_zip(tmp_path / "colabsearch" / "unpaired" / "0000000000000005.zip", now - 9000)
    other = _touch_zip(tmp_path / "protenix2" / "keep_me.zip", now - 9000)

    committed, reloaded = [], []
    # Use min_age_seconds=0 so freshly created files in tmp_path (whose ctime is current wall-clock)
    # are eligible for deterministic pruning.
    receipt = prune_result_zips(
        tmp_path,
        commit=lambda: committed.append(True),
        reload=lambda: reloaded.append(True),
        cap=2,
        now=1e12,
        min_age_seconds=0,
    )
    assert receipt["state"] == "pruned"
    assert receipt["scanned_files"] == 4
    assert len(receipt["verified_removed"]) == 2
    assert not z1.exists()
    assert not z2.exists()
    assert z3.exists()
    assert z4.exists()
    assert msa.exists()
    assert other.exists()
    assert committed == [True]
    assert reloaded == [True]


def test_below_cap_does_not_mutate(tmp_path: Path) -> None:
    _touch_zip(tmp_path / "protenix2" / "0000000000000001.zip", 1000.0)
    committed = []
    receipt = prune_result_zips(
        tmp_path,
        commit=lambda: committed.append(True),
        reload=lambda: None,
        cap=10,
        now=1e12,
        min_age_seconds=0,
    )
    assert receipt["state"] == "below_cap"
    assert committed == []
