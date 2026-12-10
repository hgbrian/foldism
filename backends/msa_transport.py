"""Carry uncached MSAs between workers and materialize them on local scratch."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any


def with_msa_fallback(function: Callable[..., Any]) -> Callable[..., Any]:
    """Keep inline MSAs alive throughout one prediction, then remove local scratch."""

    @wraps(function)
    def wrapped(params: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        msa_result = params.get("msa_result") or {}
        inline = msa_result.get("inline_files")
        if not inline:
            return function(params, *args, **kwargs)
        with TemporaryDirectory(prefix="foldism-msa-") as temporary:
            replacements: dict[str, str] = {}
            for logical, content in inline.items():
                source = PurePosixPath(logical)
                if (
                    len(source.parts) != 6
                    or source.parts[:3] != ("/", "cache", "colabsearch")
                    or source.parts[3] not in {"paired", "unpaired"}
                    or any(part in {".", ".."} for part in source.parts)
                    or "\\" in logical
                    or str(source) != logical
                    or not isinstance(content, bytes)
                ):
                    raise ValueError("Invalid inline MSA file")
                destination = Path(temporary).joinpath(*source.parts[3:])
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
                replacements[str(source.parent)] = str(destination.parent)

            def replace(value: Any) -> Any:
                if isinstance(value, str):
                    for source, target in replacements.items():
                        if value == source or value.startswith(source + "/"):
                            return target + value[len(source) :]
                    return value
                if isinstance(value, dict):
                    return {key: replace(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [replace(item) for item in value]
                return value

            local_msa = replace(
                {
                    key: value
                    for key, value in msa_result.items()
                    if key != "inline_files"
                }
            )
            return function({**params, "msa_result": local_msa}, *args, **kwargs)

    return wrapped
