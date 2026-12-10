"""Keep the newest result ZIPs while protecting MSAs, weights, and recent writes."""

from __future__ import annotations

import os
import re
import stat
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from modal import Cron, Image

from .common import CACHE_VOLUME, app

RESULT_ROOTS = (
    "esmfold2",
    "protenix2",
    "protenix",
    "opendde",
    "mol1",
    "platofold",
    "alphafold2",
    "alphafold",
    "chai1",
    "boltz2",
    "openfold3",
)
RESULT_NAME = re.compile(r"[0-9a-f]{16}\.zip\Z")

ErrorReporter = Callable[[Path, str, Exception], None]


def _default_error_reporter(path: Path, operation: str, error: Exception) -> None:
    print(
        f"[cache-retention] {operation} failed for {path}: {type(error).__name__}",
        file=sys.stderr,
        flush=True,
    )


@dataclass(frozen=True)
class CacheEntry:
    path: Path
    size: int
    mtime_ns: int
    ctime_ns: int
    device: int
    inode: int

    @classmethod
    def from_stat(cls, path: Path, info: os.stat_result) -> CacheEntry:
        return cls(
            path,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_dev,
            info.st_ino,
        )


def select_prune_candidates(
    entries: Sequence[CacheEntry],
    *,
    cap: int = 100_000,
    now: float | None = None,
    min_age_seconds: int = 600,
) -> list[CacheEntry]:
    """Select globally oldest excess files, excluding recent writes or metadata changes."""
    if cap < 0 or min_age_seconds < 0:
        raise ValueError("Retention cap and minimum age must be nonnegative")
    cutoff = int(
        ((time.time() if now is None else now) - min_age_seconds) * 1_000_000_000
    )
    eligible = [
        entry for entry in entries if max(entry.mtime_ns, entry.ctime_ns) <= cutoff
    ]
    return sorted(eligible, key=lambda entry: (entry.mtime_ns, str(entry.path)))[
        : max(0, len(entries) - cap)
    ]


def _same(entry: CacheEntry, info: os.stat_result, *, renamed: bool = False) -> bool:
    current = CacheEntry.from_stat(entry.path, info)
    return (
        stat.S_ISREG(info.st_mode)
        and (current.size, current.mtime_ns, current.device, current.inode)
        == (entry.size, entry.mtime_ns, entry.device, entry.inode)
        and (renamed or current.ctime_ns == entry.ctime_ns)
    )


def prune_result_zips(
    cache_root: Path,
    *,
    commit: Callable[[], object],
    reload: Callable[[], object],
    cap: int = 100_000,
    now: float | None = None,
    min_age_seconds: int = 600,
    on_error: ErrorReporter = _default_error_reporter,
) -> dict:
    """Prune only unchanged canonical ZIPs; report storage errors without raising."""
    timestamp = time.time() if now is None else now
    receipt: dict = {
        "cap": cap,
        "checked_at": timestamp,
        "scanned_files": 0,
        "selected": [],
        "removed": [],
        "protected_changed": [],
        "retained_quarantine": [],
        "errors": [],
        "committed": False,
        "reloaded": False,
        "verified_removed": [],
    }

    def failed(path: Path, operation: str, error: Exception) -> None:
        receipt["errors"].append(
            {
                "path": str(path),
                "operation": operation,
                "error_type": type(error).__name__,
                "errno": getattr(error, "errno", None),
            }
        )
        on_error(path, operation, error)

    entries = []
    for root in RESULT_ROOTS:
        directory = cache_root / root
        try:
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or cache_root.is_symlink():
                raise OSError(f"Unsafe result root: {directory}")
            with os.scandir(directory) as children:
                for child in children:
                    if RESULT_NAME.fullmatch(child.name) and child.is_file(
                        follow_symlinks=False
                    ):
                        info = child.stat(follow_symlinks=False)
                        if stat.S_ISREG(info.st_mode):
                            entries.append(CacheEntry.from_stat(Path(child.path), info))
        except FileNotFoundError:
            continue
        except OSError as error:
            failed(directory, "read", error)
    receipt["scanned_files"] = len(entries)
    if receipt["errors"]:
        receipt["state"] = "scan_failed"
        return receipt
    selected = select_prune_candidates(
        entries, cap=cap, now=timestamp, min_age_seconds=min_age_seconds
    )
    receipt["selected"] = [str(entry.path) for entry in selected]
    receipt["protected_recent"] = sum(
        max(entry.mtime_ns, entry.ctime_ns)
        > int((timestamp - min_age_seconds) * 1_000_000_000)
        for entry in entries
    )
    removed = []
    mutated = False
    for entry in selected:
        quarantined = None
        try:
            if not _same(entry, entry.path.lstat()):
                receipt["protected_changed"].append(str(entry.path))
                continue
            quarantined = entry.path.with_name(f".retention-{uuid4().hex}.tmp")
            entry.path.rename(quarantined)
            mutated = True
            if not _same(entry, quarantined.lstat(), renamed=True):
                receipt["protected_changed"].append(str(entry.path))
                try:
                    os.link(quarantined, entry.path, follow_symlinks=False)
                except OSError as error:
                    receipt["retained_quarantine"].append(str(quarantined))
                    failed(quarantined, "write", error)
                else:
                    quarantined.unlink()
                continue
            quarantined.unlink()
            removed.append(entry)
            receipt["removed"].append(
                {
                    "path": str(entry.path),
                    "size": entry.size,
                    "mtime_ns": entry.mtime_ns,
                }
            )
        except FileNotFoundError:
            receipt["protected_changed"].append(str(entry.path))
        except OSError as error:
            if quarantined is not None:
                receipt["retained_quarantine"].append(str(quarantined))
            failed(
                quarantined if quarantined is not None else entry.path, "write", error
            )
    if not mutated and not receipt["errors"]:
        receipt["state"] = "below_cap" if len(entries) <= cap else "protected"
        return receipt
    try:
        commit()
        receipt["committed"] = True
        reload()
        receipt["reloaded"] = True
    except Exception as error:  # noqa: BLE001 - Retention must not fail predictions on provider errors.
        failed(cache_root, "commit" if not receipt["committed"] else "reload", error)
        receipt["state"] = (
            "commit_failed" if not receipt["committed"] else "reload_failed"
        )
        return receipt
    for entry in removed:
        try:
            entry.path.lstat()
        except FileNotFoundError:
            receipt["verified_removed"].append(str(entry.path))
        except OSError as error:
            failed(entry.path, "read", error)
        else:
            receipt["protected_changed"].append(str(entry.path))
    receipt["remaining_files_estimate"] = len(entries) - len(
        receipt["verified_removed"]
    )
    receipt["state"] = (
        "partial" if receipt["errors"] or receipt["protected_changed"] else "pruned"
    )
    return receipt


retention_image = Image.debian_slim(python_version="3.12")


@app.function(
    image=retention_image,
    volumes={"/cache": CACHE_VOLUME},
    schedule=Cron("17 * * * *"),
    timeout=600,
)
def prune_foldism_cache(cap: int = 100_000, min_age_seconds: int = 600) -> dict:
    """Hourly retention job keeping the newest result ZIPs across all backends."""
    return prune_result_zips(
        Path("/cache"),
        commit=CACHE_VOLUME.commit,
        reload=CACHE_VOLUME.reload,
        cap=cap,
        min_age_seconds=min_age_seconds,
    )
