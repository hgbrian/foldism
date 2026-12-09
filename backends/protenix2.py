# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""Protenix-v2 backend on Modal powered by native CUDA `colabfold-cuda` (`cf-af3`)."""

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
    protenix2_cache_key,
)

PROTENIX2_MODEL_NAME = "protenix2"
PROTENIX2_PACKAGE_VERSION = COLABFOLD_CUDA_RUNTIME


@app.function(
    image=colabfold_cuda_image,
    gpu="H100",
    cpu=4,
    memory=32_768,
    timeout=TIMEOUT * 60,
    scaledown_window=60,
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def protenix2_predict(
    params: dict[str, Any], overwrite: bool = False, job_id: str | None = None
) -> list:
    """Run Protenix-v2 structure prediction via native `cf-af3` on H100."""
    return run_af3_backend(
        method="protenix2",
        cf_model="protenix2",
        default_cycles=10,
        cache_key=protenix2_cache_key(params),
        params=params,
        overwrite=overwrite,
        job_id=job_id,
    )
