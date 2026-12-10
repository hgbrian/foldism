"""Unit tests for single-ZIP result_cache with legacy directory fallback."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from backends.result_cache import (
    cache_outputs,
    read_cached_outputs,
    reload_cache,
    write_cached_outputs,
)


def test_roundtrip_zip_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "protenix2" / "0123456789abcdef"
    outputs = [(Path("model_0.cif"), b"data_model\n"), (Path("scores.json"), b'{"iptm": 0.9}')]
    committed = []

    assert cache_outputs(cache_path, outputs, commit=lambda: committed.append(True))
    assert committed == [True]
    assert cache_path.with_suffix(".zip").is_file()
    assert not cache_path.exists()

    loaded = read_cached_outputs(cache_path)
    assert loaded == outputs


def test_legacy_directory_cache_still_readable(tmp_path: Path) -> None:
    cache_path = tmp_path / "esmfold2" / "fedcba9876543210"
    cache_path.mkdir(parents=True)
    (cache_path / "model.cif").write_bytes(b"legacy-cif")
    (cache_path / "_COMPLETE").write_bytes(b"")

    loaded = read_cached_outputs(cache_path)
    assert loaded == [(Path("model.cif"), b"legacy-cif")]


def test_incomplete_or_corrupt_zip_is_cache_miss(tmp_path: Path) -> None:
    cache_path = tmp_path / "mol1" / "aaaaaaaaaaaaaaaa"
    cache_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(cache_path.with_suffix(".zip"), "w") as zf:
        zf.writestr("model.cif", b"no-marker")
    assert read_cached_outputs(cache_path) is None

    cache_path.with_suffix(".zip").write_bytes(b"not a zip")
    assert read_cached_outputs(cache_path) is None


def test_cache_outputs_nonfatal_on_commit_error(tmp_path: Path) -> None:
    cache_path = tmp_path / "platofold" / "bbbbbbbbbbbbbbbb"
    errors = []

    def bad_commit() -> None:
        raise OSError("volume full")

    ok = cache_outputs(
        cache_path,
        [(Path("a.cif"), b"x")],
        commit=bad_commit,
        on_error=lambda p, op, err: errors.append((p, op, type(err))),
    )
    assert ok is False
    assert errors == [(cache_path, "commit", OSError)]


def test_validator_rejects_incomplete_outputs(tmp_path: Path) -> None:
    cache_path = tmp_path / "opendde" / "cccccccccccccccc"
    write_cached_outputs(
        cache_path,
        [(Path("model.cif"), b"x")],
        validate=lambda d: (d / "required.npz").exists(),
    )
    # Written without _COMPLETE marker, so read returns None
    assert cache_path.with_suffix(".zip").is_file()
    assert read_cached_outputs(cache_path) is None


def test_rejects_path_traversal(tmp_path: Path) -> None:
    cache_path = tmp_path / "protenix2" / "dddddddddddddddd"
    with pytest.raises(ValueError, match="Invalid cached output path"):
        write_cached_outputs(cache_path, [(Path("../escape.cif"), b"bad")])


def test_reload_cache_nonfatal() -> None:
    errors = []
    ok = reload_cache(
        lambda: (_ for _ in ()).throw(RuntimeError("transient")),
        on_error=lambda p, op, err: errors.append((op, type(err))),
    )
    assert ok is False
    assert errors == [("reload", RuntimeError)]
