"""Backend prediction functions for AlphaFold 2, ESMFold 2, OpenDDE, Mol-1, Protenix-v2, and Platofold.

All 6 backends run native C++/CUDA binaries from `sokrypton/colabfold-cuda`
(`cf-af3`, `cf-ef2`, `cf-af2`) in one lightweight CUDA-only Modal image (zero
PyTorch, zero JAX) with weights cached on `foldism-models` (`/models/colabfold-cuda`).
Protenix-v2, Mol-1, OpenDDE, and Platofold run on H100 (faster and cheaper per fold
than L40S); AlphaFold 2 and ESMFold 2 run on L40S.
"""

from .alphafold2 import alphafold_predict
from .cache_retention import prune_foldism_cache
from .colabsearch import colabsearch_fetch
from .common import (
    CACHE_VOLUME,
    FOLDING_APPS,
    app,
    check_cache,
    convert_for_app,
    get_cache_key,
    get_cache_subdir,
)
from .esmfold2 import esmfold2_predict
from .mol1 import mol1_predict
from .opendde import opendde_predict
from .platofold import platofold_predict
from .protenix2 import protenix2_predict

__all__ = [
    "CACHE_VOLUME",
    "FOLDING_APPS",
    "alphafold_predict",
    "app",
    "check_cache",
    "colabsearch_fetch",
    "convert_for_app",
    "esmfold2_predict",
    "get_cache_key",
    "get_cache_subdir",
    "mol1_predict",
    "opendde_predict",
    "platofold_predict",
    "protenix2_predict",
    "prune_foldism_cache",
]
