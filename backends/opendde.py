# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""OpenDDE backend on Modal powered by native CUDA `colabfold-cuda` (`cf-af3`)."""

from __future__ import annotations

from typing import Any

from .colabfold_cuda import (
    COLABFOLD_CUDA_RUNTIME,
    colabfold_cuda_image,
    run_af3_backend,
)
from .common import (
    CACHE_VOLUME,
    MODEL_VOLUME,
    TIMEOUT,
    app,
    opendde_cache_key,
)

OPENDDE_MODEL_NAME = "opendde"
OPENDDE_REVISION = COLABFOLD_CUDA_RUNTIME


@app.function(
    image=colabfold_cuda_image,
    gpu="H100",
    cpu=4,
    memory=32_768,
    timeout=TIMEOUT * 60,
    scaledown_window=60,
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def opendde_predict(
    params: dict[str, Any], overwrite: bool = False, job_id: str | None = None
) -> list:
    """Run OpenDDE v1 structure prediction via native `cf-af3` on H100."""
    return run_af3_backend(
        method="opendde",
        cf_model="opendde",
        default_cycles=10,
        cache_key=opendde_cache_key(params),
        params=params,
        overwrite=overwrite,
        job_id=job_id,
    )
