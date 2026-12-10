"""Store each prediction as one ZIP, while reading legacy cache directories."""

from __future__ import annotations

import os
import sys
import zipfile
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory

Validator = Callable[[Path], bool]
ErrorReporter = Callable[[Path, str, Exception], None]


def _default_error_reporter(cache_path: Path, operation: str, error: Exception) -> None:
    print(
        f"[result-cache] {operation} failed for {cache_path}: {type(error).__name__}",
        file=sys.stderr,
        flush=True,
    )


def _relative_path(name: str) -> Path:
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or path.as_posix() != name
        or path.name == "_COMPLETE"
    ):
        raise ValueError(f"Invalid cached output path: {name}")
    return Path(name)


def _ready(outputs: list[tuple[Path, bytes]], validate: Validator | None) -> bool:
    if not outputs:
        return False
    if validate is None:
        return True
    # Confidence validation must use scratch disk, never expand files on the Volume.
    with TemporaryDirectory(prefix="foldism-cache-") as temporary:
        directory = Path(temporary)
        for relative, content in outputs:
            destination = directory / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
        return validate(directory)


def read_cached_outputs(
    cache_path: Path,
    *,
    validate: Validator | None = None,
    on_error: ErrorReporter = _default_error_reporter,
) -> list[tuple[Path, bytes]] | None:
    """Treat cache access errors as misses, so prediction can continue."""
    try:
        return _read_cached_outputs(cache_path, validate=validate)
    except Exception as error:  # noqa: BLE001 - Optional cache access must not fail prediction.
        on_error(cache_path, "read", error)
        return None


def _read_cached_outputs(
    cache_path: Path, *, validate: Validator | None = None
) -> list[tuple[Path, bytes]] | None:
    """Return a complete archive or legacy entry, or None for a cache miss."""
    archive_path = cache_path.with_suffix(".zip")
    if archive_path.exists():
        try:
            with zipfile.ZipFile(archive_path) as archive:
                names = archive.namelist()
                if "_COMPLETE" not in names or len(names) != len(set(names)):
                    return None
                outputs = [
                    (_relative_path(name), archive.read(name))
                    for name in names
                    if name != "_COMPLETE"
                ]
            return outputs if _ready(outputs, validate) else None
        except (
            OSError,
            ValueError,
            zipfile.BadZipFile,
            EOFError,
            zlib.error,
            RuntimeError,
            NotImplementedError,
        ):
            return None
    if not (cache_path / "_COMPLETE").is_file():
        return None
    if validate is not None and not validate(cache_path):
        return None
    return [
        (path.relative_to(cache_path), path.read_bytes())
        for path in sorted(cache_path.rglob("*"))
        if path.is_file() and path.name != "_COMPLETE"
    ]


def write_cached_outputs(
    cache_path: Path,
    outputs: Sequence[tuple[Path | str, bytes]],
    *,
    validate: Validator | None = None,
    on_error: ErrorReporter = _default_error_reporter,
) -> None:
    """Publish one ZIP atomically; retain failed outputs without a completion marker."""
    files = [(_relative_path(str(path)), content) for path, content in outputs]
    if len({path for path, _ in files}) != len(files):
        raise ValueError("Duplicate cached output paths")
    ready = _ready(files, validate)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            dir=cache_path.parent,
            prefix=f".{cache_path.name}-",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            # PAE/NPZ files are already compressed. Avoid recompression on GPU workers.
            with zipfile.ZipFile(
                temporary, "w", compression=zipfile.ZIP_STORED
            ) as archive:
                for relative, content in files:
                    archive.writestr(relative.as_posix(), content)
                if ready:
                    archive.writestr("_COMPLETE", b"")
        os.replace(temporary_path, cache_path.with_suffix(".zip"))
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as error:
                on_error(cache_path, "temporary-file cleanup", error)


def cache_outputs(
    cache_path: Path,
    outputs: Sequence[tuple[Path | str, bytes]],
    *,
    validate: Validator | None = None,
    commit: Callable[[], object] | None = None,
    on_error: ErrorReporter = _default_error_reporter,
) -> bool:
    """Attempt optional cache persistence without losing a completed prediction."""
    operation = "write"
    try:
        write_cached_outputs(cache_path, outputs, validate=validate, on_error=on_error)
        if commit is not None:
            operation = "commit"
            commit()
        return True
    except Exception as error:  # noqa: BLE001 - Return completed outputs after any cache failure.
        on_error(cache_path, operation, error)
        return False


def reload_cache(
    reload: Callable[[], object],
    *,
    on_error: ErrorReporter = _default_error_reporter,
) -> bool:
    """Refresh an optional cache without making it a prediction dependency."""
    try:
        reload()
        return True
    except Exception as error:  # noqa: BLE001 - Volume refresh is optional for prediction.
        on_error(Path("/cache"), "reload", error)
        return False
