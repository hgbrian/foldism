"""Unit tests for inline MSA scratch transport fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from backends.msa_transport import with_msa_fallback


def test_passthrough_when_no_inline_files() -> None:
    seen = {}

    @with_msa_fallback
    def fn(params: dict) -> str:
        seen.update(params)
        return "ok"

    assert fn({"msa_result": {"unpaired": {"ACDE": "/cache/colabsearch/unpaired/abc"}}}) == "ok"
    assert seen["msa_result"]["unpaired"]["ACDE"] == "/cache/colabsearch/unpaired/abc"


def test_materializes_inline_files_and_cleans_up() -> None:
    temp_dirs: list[Path] = []

    @with_msa_fallback
    def fn(params: dict) -> bytes:
        msa = params["msa_result"]
        assert "inline_files" not in msa
        unpaired_dir = Path(msa["unpaired"]["ACDE"])
        paired_dir = Path(msa["paired_dir"])
        temp_dirs.extend([unpaired_dir, paired_dir])
        return (unpaired_dir / "merged.a3m").read_bytes() + (paired_dir / "pair.a3m").read_bytes()

    params = {
        "msa_result": {
            "unpaired": {"ACDE": "/cache/colabsearch/unpaired/0123456789abcdef"},
            "paired_dir": "/cache/colabsearch/paired/fedcba9876543210",
            "inline_files": {
                "/cache/colabsearch/unpaired/0123456789abcdef/merged.a3m": b">q\nACDE\n",
                "/cache/colabsearch/paired/fedcba9876543210/pair.a3m": b">p\nACDE\n",
            },
        }
    }
    assert fn(params) == b">q\nACDE\n>p\nACDE\n"
    assert all(not d.exists() for d in temp_dirs)


def test_rejects_invalid_inline_paths() -> None:
    @with_msa_fallback
    def fn(params: dict) -> None:
        return None

    with pytest.raises(ValueError, match="Invalid inline MSA file"):
        fn({"msa_result": {"inline_files": {"/etc/passwd": b"nope"}}})
