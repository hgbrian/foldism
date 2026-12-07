# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Platofold cross-model trunk alignment, distogram entropy, and precision fusion.

Standalone module copied into Modal backend images (like ``confidence.py``).
Core math runs in pure NumPy; PyTorch helpers import ``torch`` lazily so CPU
tests and lightweight Modal routers can import this file without PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

# =============================================================================
# Model & Recipe Specifications
# =============================================================================


@dataclass(frozen=True)
class TrunkSpec:
    """Pairformer trunk channel dimensions for one folding model."""

    name: str
    c_z: int
    c_s: int | None


MODEL_SPECS: dict[str, TrunkSpec] = {
    "mol1": TrunkSpec("mol1", c_z=448, c_s=384),
    "protenix2": TrunkSpec("protenix2", c_z=256, c_s=384),
    "opendde2": TrunkSpec("opendde2", c_z=512, c_s=512),
    "esmfold2": TrunkSpec("esmfold2", c_z=256, c_s=None),
}

AF3_RECIPIENTS: frozenset[str] = frozenset({"mol1", "protenix2"})

# Verified distogram head geometry for each pinned upstream checkpoint.
DISTOGRAM_HEAD_SPECS: dict[str, dict[str, Any]] = {
    "esmfold2": {
        "n_bins": 64,
        "c_z": 256,
        "min_bin": 2.0,
        "max_bin": 22.0,
        "bias_multiplier": 1.0,
        "symmetrize_mode": "sum",
    },
    "protenix2": {
        "n_bins": 64,
        "c_z": 256,
        "min_bin": 2.3125,
        "max_bin": 21.6875,
        "bias_multiplier": 2.0,
        "symmetrize_mode": "sum",
    },
    "mol1": {
        "n_bins": 64,
        "c_z": 448,
        "min_bin": 2.3125,
        "max_bin": 21.6875,
        "bias_multiplier": 2.0,
        "symmetrize_mode": "sum",
    },
    "opendde2": {
        "n_bins": 96,
        "c_z": 512,
        "min_bin": 2.25,
        "max_bin": 25.75,
        "bias_multiplier": 2.0,
        "symmetrize_mode": "sum",
    },
}


@dataclass(frozen=True)
class PlatofoldRecipe:
    """Immutable configuration for one Platofold latent-fusion recipe."""

    name: str
    donors: tuple[str, ...]
    recipient: str
    temperature: float = 0.15
    recycle_cleanup: int = 1
    num_samples: int = 6
    num_steps: int = 200
    selection: str = "self_consensus"
    description: str = ""


DEFAULT_PLATOFOLD_RECIPE = "platofold_4m_ptx"

PLATOFOLD_RECIPES: dict[str, PlatofoldRecipe] = {
    "platofold_4m_ptx": PlatofoldRecipe(
        name="platofold_4m_ptx",
        donors=("mol1", "protenix2", "opendde2", "esmfold2"),
        recipient="protenix2",
        temperature=0.15,
        recycle_cleanup=1,
        num_samples=6,
        num_steps=200,
        selection="self_consensus",
        description="4-model fusion into Protenix-v2 (default, ~3x faster diffusion)",
    ),
    "platofold_4m_mol1": PlatofoldRecipe(
        name="platofold_4m_mol1",
        donors=("mol1", "protenix2", "opendde2", "esmfold2"),
        recipient="mol1",
        temperature=0.15,
        recycle_cleanup=1,
        num_samples=6,
        num_steps=200,
        selection="self_consensus",
        description="4-model fusion into Mol-1 (+1/75 DockQ, ~1.8x slower wall-clock)",
    ),
    "platofold_3m_ptx": PlatofoldRecipe(
        name="platofold_3m_ptx",
        donors=("mol1", "protenix2", "opendde2"),
        recipient="protenix2",
        temperature=0.15,
        recycle_cleanup=1,
        num_samples=6,
        num_steps=200,
        selection="self_consensus",
        description="3-model fusion (Mol-1 + Protenix-v2 + OpenDDE-v2) into Protenix-v2",
    ),
    "platofold_3m_mol1": PlatofoldRecipe(
        name="platofold_3m_mol1",
        donors=("mol1", "protenix2", "opendde2"),
        recipient="mol1",
        temperature=0.15,
        recycle_cleanup=1,
        num_samples=6,
        num_steps=200,
        selection="self_consensus",
        description="3-model fusion (Mol-1 + Protenix-v2 + OpenDDE-v2) into Mol-1",
    ),
    "platofold_2m_ptx": PlatofoldRecipe(
        name="platofold_2m_ptx",
        donors=("mol1", "protenix2"),
        recipient="protenix2",
        temperature=0.15,
        recycle_cleanup=1,
        num_samples=6,
        num_steps=200,
        selection="self_consensus",
        description="2-model fusion (Mol-1 + Protenix-v2) into Protenix-v2",
    ),
    "platofold_2m_mol1": PlatofoldRecipe(
        name="platofold_2m_mol1",
        donors=("mol1", "protenix2"),
        recipient="mol1",
        temperature=0.15,
        recycle_cleanup=1,
        num_samples=6,
        num_steps=200,
        selection="self_consensus",
        description="2-model fusion (Mol-1 + Protenix-v2) into Mol-1",
    ),
}

# Verified SHA-256 digests for the closed-form ridge alignment maps (v1)
# and distogram heads fit on 150 pre-cutoff complexes.
PLATOFOLD_MAPS_VERSION = "v1-ridge-20261207"

PLATOFOLD_MAP_SHA256: dict[str, str] = {
    "alignments/esmfold2_to_mol1_ridge.npz": (
        "4b825254124b6c8b648aeb4bb7533af765153c833b84ab2ca2e44509b0e2fb9b"
    ),
    "alignments/protenix2_to_mol1_ridge.npz": (
        "3dd8b87c0b1167ced2d86f91868b5ae98d6daf24ab14af0e944bbe30731fd5ea"
    ),
    "alignments/opendde2_to_mol1_ridge.npz": (
        "a90e1aea76a688a2e6f2fc78af01bf54149aae9c151aa8769407cf9a87527f01"
    ),
    "alignments/esmfold2_to_protenix2_ridge.npz": (
        "bb9bcfdae5a05bc83985d50e27fe82b62e807fa1253b35ff3b6061a1f2d74587"
    ),
    "alignments/mol1_to_protenix2_ridge.npz": (
        "bc9e5268bec42013f4badc432242a49ad6edfd75cfb7c90b88bef9cf99a2ee80"
    ),
    "alignments/opendde2_to_protenix2_ridge.npz": (
        "7aa5b265461efef6e81f9ccd86e33bdd7f1d1585009378c84313b9d98f6e338b"
    ),
    "distogram_heads/esmfold2.npz": (
        "08e5a9a7cab4b64be3a19da3dbae013bc1d25d42c4f7de8cf14418fc8c042c07"
    ),
    "distogram_heads/mol1.npz": (
        "3b43a4ddc3caf38008e83e433b0e663598fe67bd6d44c705c4ded9711f6665a5"
    ),
    "distogram_heads/opendde2.npz": (
        "87170e75ec5ba03912da6420e26ed07cfc6fafd8a87e0d3e29910301d507839e"
    ),
    "distogram_heads/protenix2.npz": (
        "6be2404c1212d63b2fc071668cfee65b54de1d5a6a347f31dc2e87b0e8064611"
    ),
}

FP32_MAX_LEN = 512


def resolve_recipe(
    recipe_name: str | None = None,
    *,
    recipient: str | None = None,
    donors: Sequence[str] | None = None,
    temperature: float | None = None,
    recycle_cleanup: int | None = None,
    num_samples: int | None = None,
    num_steps: int | None = None,
) -> PlatofoldRecipe:
    """Resolve and validate a Platofold recipe with optional overrides."""
    name = (recipe_name or DEFAULT_PLATOFOLD_RECIPE).strip()
    if name not in PLATOFOLD_RECIPES:
        valid = ", ".join(sorted(PLATOFOLD_RECIPES))
        raise ValueError(f"Unknown Platofold recipe {name!r}; expected one of: {valid}")
    base = PLATOFOLD_RECIPES[name]
    rec_donors = tuple(donors) if donors is not None else base.donors
    rec_recipient = recipient if recipient is not None else base.recipient
    rec_temp = float(temperature) if temperature is not None else base.temperature
    rec_rc = (
        int(recycle_cleanup) if recycle_cleanup is not None else base.recycle_cleanup
    )
    rec_samples = int(num_samples) if num_samples is not None else base.num_samples
    rec_steps = int(num_steps) if num_steps is not None else base.num_steps

    if not rec_donors:
        raise ValueError("Platofold recipe requires at least one donor")
    if len(set(rec_donors)) != len(rec_donors):
        raise ValueError(f"Duplicate donors in recipe: {rec_donors}")
    for donor in rec_donors:
        if donor not in MODEL_SPECS:
            raise ValueError(f"Unknown Platofold donor: {donor!r}")
    if rec_recipient not in AF3_RECIPIENTS:
        valid_rec = ", ".join(sorted(AF3_RECIPIENTS))
        raise ValueError(
            f"Unsupported Platofold recipient {rec_recipient!r}; expected one of: {valid_rec}"
        )
    if not math.isfinite(rec_temp) or rec_temp <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {rec_temp}")
    if rec_rc < 0:
        raise ValueError(f"recycle_cleanup must be >= 0, got {rec_rc}")
    if rec_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {rec_samples}")
    if rec_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {rec_steps}")

    return PlatofoldRecipe(
        name=base.name,
        donors=rec_donors,
        recipient=rec_recipient,
        temperature=rec_temp,
        recycle_cleanup=rec_rc,
        num_samples=rec_samples,
        num_steps=rec_steps,
        selection=base.selection,
        description=base.description,
    )


def required_alignment_files(recipe: PlatofoldRecipe) -> list[str]:
    """Return relative paths of ridge alignment files needed by ``recipe``."""
    return [
        f"alignments/{donor}_to_{recipe.recipient}_ridge.npz"
        for donor in recipe.donors
        if donor != recipe.recipient
    ]


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Compute SHA-256 of ``path`` and raise ValueError on mismatch."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: got {digest}, expected {expected_sha256}"
        )
    return digest


# =============================================================================
# Alignment Map Loading & Validation
# =============================================================================


@dataclass(frozen=True)
class LinearMapNP:
    """Affine linear transform ``y = mu_y + scale * ((x - mu_x) @ matrix)``."""

    mu_x: np.ndarray
    mu_y: np.ndarray
    matrix: np.ndarray
    scale: float = 1.0


def _read_linear(data: Mapping[str, np.ndarray], prefix: str) -> LinearMapNP | None:
    if f"{prefix}mu_x" not in data:
        return None
    matrix_key = next(
        (k for k in (f"{prefix}matrix", f"{prefix}W", f"{prefix}R") if k in data),
        None,
    )
    if matrix_key is None:
        raise KeyError(
            f"Map archive has {prefix}mu_x without matrix; keys={sorted(data)}"
        )
    mu_x = np.asarray(data[f"{prefix}mu_x"], dtype=np.float64).reshape(-1)
    mu_y = np.asarray(data[f"{prefix}mu_y"], dtype=np.float64).reshape(-1)
    matrix = np.asarray(data[matrix_key], dtype=np.float64)
    scale_key = f"{prefix}scale"
    scale = (
        float(np.asarray(data[scale_key]).reshape(-1)[0]) if scale_key in data else 1.0
    )
    if matrix.shape != (mu_x.shape[0], mu_y.shape[0]):
        raise ValueError(
            f"Map prefix {prefix!r}: matrix {matrix.shape} != ({mu_x.shape[0]}, {mu_y.shape[0]})"
        )
    if not (
        np.isfinite(mu_x).all()
        and np.isfinite(mu_y).all()
        and np.isfinite(matrix).all()
        and math.isfinite(scale)
    ):
        raise ValueError(f"Non-finite values in linear map prefix {prefix!r}")
    return LinearMapNP(mu_x=mu_x, mu_y=mu_y, matrix=matrix, scale=scale)


def _npz_dict(raw: bytes) -> dict[str, np.ndarray]:
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def parse_alignment_npz(z_bytes: bytes, s_bytes: bytes | None = None) -> dict[str, Any]:
    """Parse a combined ``{src}_to_{dst}_ridge.npz`` or legacy split z/s archive."""
    data = _npz_dict(z_bytes)
    if "z_off_mu_x" in data:
        z_off = _read_linear(data, "z_off_")
        has_diag = bool(np.asarray(data.get("z_has_diagonal", False)).reshape(-1)[0])
        z_diag = (
            _read_linear(data, "z_diag_") if has_diag or "z_diag_mu_x" in data else None
        )
    elif "off_mu_x" in data:
        z_off = _read_linear(data, "off_")
        has_diag = bool(np.asarray(data.get("has_diagonal", False)).reshape(-1)[0])
        z_diag = (
            _read_linear(data, "diag_") if has_diag or "diag_mu_x" in data else None
        )
    elif "z_mu_x" in data:
        z_off, z_diag = _read_linear(data, "z_"), None
    elif "mu_x" in data and s_bytes is not None:
        z_off, z_diag = _read_linear(data, ""), None
    else:
        raise KeyError(f"Unrecognized pair-map keys: {sorted(data)}")
    if z_off is None:
        raise KeyError("Alignment archive is missing off-diagonal pair map")

    s_map = _read_linear(data, "s_")
    if s_map is None and s_bytes is not None:
        s_data = _npz_dict(s_bytes)
        s_map = _read_linear(s_data, "") or _read_linear(s_data, "s_")

    meta: dict[str, Any] = {}
    if "meta_json" in data:
        meta = json.loads(str(np.asarray(data["meta_json"]).reshape(-1)[0]))
    if "s_source" in data:
        meta.setdefault("s_source", str(np.asarray(data["s_source"]).reshape(-1)[0]))
    return {"z_off": z_off, "z_diag": z_diag, "s": s_map, "meta": meta}


def load_alignment_file(
    path: Path, src: str, dst: str, *, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Load, verify, and validate one ridge alignment ``.npz`` file from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing Platofold alignment map: {path}")
    if expected_sha256 is not None:
        verify_file_sha256(path, expected_sha256)
    maps = parse_alignment_npz(path.read_bytes())
    maps["s_source"] = validate_alignment(maps, src, dst)
    return maps


def validate_alignment(maps: Mapping[str, Any], src: str, dst: str) -> str | None:
    """Validate map shapes for ``src -> dst`` and return the ``s`` source mode."""
    c_z_src, c_s_src = MODEL_SPECS[src].c_z, MODEL_SPECS[src].c_s
    c_z_dst, c_s_dst = MODEL_SPECS[dst].c_z, MODEL_SPECS[dst].c_s
    for key in ("z_off", "z_diag"):
        linear = maps.get(key)
        if linear is not None and linear.matrix.shape != (c_z_src, c_z_dst):
            raise ValueError(
                f"{src}->{dst} {key} matrix {linear.matrix.shape} != ({c_z_src}, {c_z_dst})"
            )
    if c_s_dst is None:
        return None
    s_map = maps.get("s")
    if s_map is None:
        raise ValueError(f"{src}->{dst}: recipient needs s, but archive has no s map")
    in_dim, out_dim = s_map.matrix.shape
    if out_dim != c_s_dst:
        raise ValueError(f"{src}->{dst}: s map output {out_dim} != {c_s_dst}")
    if in_dim == 3 * c_z_src:
        return "z_features"
    if c_s_src is not None and in_dim == c_s_src:
        return "native_s"
    raise ValueError(
        f"{src}->{dst}: s map input {in_dim} matches neither c_s={c_s_src} nor 3*c_z={3 * c_z_src}"
    )


# =============================================================================
# Pure NumPy Alignment, Distogram Entropy, and Precision Fusion
# =============================================================================


def apply_linear_np(x: np.ndarray, linear: LinearMapNP) -> np.ndarray:
    """Apply ``y = mu_y + scale * ((x - mu_x) @ matrix)`` in float32."""
    x32 = np.asarray(x, dtype=np.float32)
    mu_x = linear.mu_x.astype(np.float32)
    mu_y = linear.mu_y.astype(np.float32)
    mat = linear.matrix.astype(np.float32)
    return mu_y + np.float32(linear.scale) * ((x32 - mu_x) @ mat)


def s_features_from_z_np(z: np.ndarray) -> np.ndarray:
    """Build ``(L, 3*c_z)`` features ``[diag(z), row_mean(z), col_mean(z)]`` in float32."""
    z32 = np.asarray(z, dtype=np.float32)
    if z32.ndim != 3 or z32.shape[0] != z32.shape[1]:
        raise ValueError(f"Expected z shape (L, L, c_z), got {z32.shape}")
    length = z32.shape[0]
    idx = np.arange(length)
    diag = z32[idx, idx]
    row_mean = z32.mean(axis=1)
    col_mean = z32.mean(axis=0)
    return np.concatenate([diag, row_mean, col_mean], axis=-1).astype(
        np.float32, copy=False
    )


def apply_pair_map_np(z: np.ndarray, maps: Mapping[str, Any]) -> np.ndarray:
    """Map donor ``z (L, L, c_src)`` to ``(L, L, c_dst)`` using off-diag and diag maps."""
    z32 = np.asarray(z, dtype=np.float32)
    length = z32.shape[0]
    z_out = apply_linear_np(z32, maps["z_off"])
    z_diag = maps.get("z_diag")
    if z_diag is not None:
        idx = np.arange(length)
        z_out[idx, idx] = apply_linear_np(z32[idx, idx], z_diag)
    return z_out


def align_trunk_np(
    *,
    donor: str,
    recipient: str,
    z: np.ndarray,
    s: np.ndarray | None,
    maps: Mapping[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Map one donor trunk into recipient space in float32 NumPy."""
    need_s = MODEL_SPECS[recipient].c_s is not None
    if donor == recipient:
        return (
            np.asarray(z, dtype=np.float32),
            (np.asarray(s, dtype=np.float32) if need_s and s is not None else None),
        )
    if maps is None:
        raise ValueError(f"{donor}->{recipient} needs an alignment map")
    s_source = maps.get("s_source") or validate_alignment(maps, donor, recipient)
    z_al = apply_pair_map_np(z, maps)
    if not need_s:
        return z_al, None
    if s_source == "z_features":
        s_al = apply_linear_np(s_features_from_z_np(z), maps["s"])
    else:
        if s is None:
            raise ValueError(f"{donor}->{recipient}: s map needs native donor s")
        s_al = apply_linear_np(s, maps["s"])
    return z_al, s_al


def compute_distogram_bin_centers(
    min_bin: float, max_bin: float, n_bins: int
) -> np.ndarray:
    """Compute uniform distogram bin centers matching all four folding models."""
    if n_bins < 1 or max_bin <= min_bin:
        raise ValueError(
            f"Invalid bin spec: min_bin={min_bin}, max_bin={max_bin}, n_bins={n_bins}"
        )
    bin_width = (max_bin - min_bin) / float(n_bins)
    boundaries = np.linspace(min_bin, max_bin - bin_width, n_bins, dtype=np.float32)
    return (boundaries + 0.5 * bin_width).astype(np.float32)


def make_distogram_head_np(
    model_key: str, weight: np.ndarray, raw_bias: np.ndarray
) -> dict[str, Any]:
    """Build a distogram head dict from linear ``(weight, raw_bias)`` arrays."""
    if model_key not in DISTOGRAM_HEAD_SPECS:
        raise ValueError(f"Unknown model key for distogram head: {model_key!r}")
    spec = DISTOGRAM_HEAD_SPECS[model_key]
    w32 = np.asarray(weight, dtype=np.float32)
    b32 = np.asarray(raw_bias, dtype=np.float32).reshape(-1)
    expected_w = (spec["n_bins"], spec["c_z"])
    if w32.shape != expected_w or b32.shape != (spec["n_bins"],):
        raise ValueError(
            f"{model_key}: head shapes {w32.shape}/{b32.shape} != {expected_w}"
        )
    effective_bias = (float(spec["bias_multiplier"]) * b32).astype(np.float32)
    centers = compute_distogram_bin_centers(
        spec["min_bin"], spec["max_bin"], spec["n_bins"]
    )
    return {
        "weight": w32,
        "bias": effective_bias,
        "sym_mode": "z_sum",
        "bin_centers": centers,
        "contact_mask": centers < 12.0,
    }


def load_distogram_head_np(npz_bytes: bytes) -> dict[str, Any]:
    """Load a dumped distogram head ``.npz`` as NumPy float32 arrays."""
    data = _npz_dict(npz_bytes)
    weight = np.asarray(data["weight"], dtype=np.float32)
    if "effective_bias" in data:
        bias = np.asarray(data["effective_bias"], dtype=np.float32)
        sym_mode = "z_sum"
    else:
        bias = np.asarray(
            data["raw_bias"] if "raw_bias" in data else data["bias"], dtype=np.float32
        )
        sym_mode = (
            str(data["symmetrize_mode"].item()) if "symmetrize_mode" in data else "sum"
        )
    centers = np.asarray(data["bin_centers"], dtype=np.float32)
    return {
        "weight": weight,
        "bias": bias,
        "sym_mode": sym_mode,
        "bin_centers": centers,
        "contact_mask": centers < 12.0,
    }


def compute_distogram_entropy_np(
    z: np.ndarray, head: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized distogram entropy ``H(i, j)`` and ``P(d < 12 A)`` in NumPy."""
    z32 = np.asarray(z, dtype=np.float32)
    weight = np.asarray(head["weight"], dtype=np.float32)
    bias = np.asarray(head["bias"], dtype=np.float32)
    sym_mode = str(head["sym_mode"])
    contact_mask = np.asarray(head["contact_mask"], dtype=bool)

    raw = z32 @ weight.T
    mate = np.swapaxes(raw, 0, 1)
    if sym_mode == "z_sum":
        logits = raw + mate + bias
    elif sym_mode == "sum":
        logits = (raw + bias) + (mate + bias)
    elif sym_mode == "mean":
        logits = 0.5 * ((raw + bias) + (mate + bias))
    else:
        logits = raw + bias

    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_sum_exp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    log_p = shifted - log_sum_exp
    probs = np.exp(log_p)

    log_n_bins = math.log(float(weight.shape[0]))
    entropy = np.clip(-(probs * log_p).sum(axis=-1) / log_n_bins, 0.0, 1.0).astype(
        np.float32
    )
    contact = np.clip(probs[..., contact_mask].sum(axis=-1), 0.0, 1.0).astype(
        np.float32
    )
    return entropy, contact


def precision_fuse_np(
    *,
    z_list: Sequence[np.ndarray],
    s_list: Sequence[np.ndarray | None],
    entropies: Sequence[np.ndarray],
    contact_probs: Sequence[np.ndarray],
    temperature: float = 0.15,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Fuse ``K >= 1`` aligned trunks using ``softmax(-H_k / temperature)``.

    Matches ``precision_fuse_torch`` and ``modal_4x4.py``.
    """
    k = len(z_list)
    if not (k == len(s_list) == len(entropies) == len(contact_probs)) or k < 1:
        raise ValueError(f"Need >= 1 aligned trunk with matching lists, got {k}")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature}")

    length = int(z_list[0].shape[0])
    if k == 1:
        pair_w = np.ones((1, length, length), dtype=np.float32)
        res_w = np.ones((1, length), dtype=np.float32)
        z_out = np.asarray(z_list[0], dtype=np.float32).copy()
        s_out = (
            None
            if s_list[0] is None
            else np.asarray(s_list[0], dtype=np.float32).copy()
        )
        return z_out, s_out, pair_w, res_w

    h_stack = np.stack([np.asarray(h, dtype=np.float32) for h in entropies], axis=0)
    scaled = -h_stack / np.float32(temperature)
    scaled -= scaled.max(axis=0, keepdims=True)
    exp_w = np.exp(scaled)
    pair_w = (exp_w / exp_w.sum(axis=0, keepdims=True)).astype(np.float32)

    z_stack = np.stack([np.asarray(z, dtype=np.float32) for z in z_list], axis=0)
    z_fused = np.sum(pair_w[:, :, :, None] * z_stack, axis=0).astype(np.float32)

    cp_stack = np.stack(
        [np.asarray(cp, dtype=np.float32) for cp in contact_probs], axis=0
    )
    importance = (pair_w * cp_stack).sum(axis=0)
    np.fill_diagonal(importance, 0.0)
    row_mass = importance.sum(axis=1)
    has_contacts = row_mass > 1e-12
    safe_mass = np.where(has_contacts, row_mass, np.ones_like(row_mass))
    norm_imp = importance / safe_mass[:, None]
    contact_res_w = (pair_w * norm_imp[None, :, :]).sum(axis=2)
    res_w = np.where(has_contacts[None, :], contact_res_w, pair_w.mean(axis=2))
    res_w = (res_w / res_w.sum(axis=0, keepdims=True)).astype(np.float32)

    s_fused = None
    if s_list[0] is not None:
        s_stack = np.stack([np.asarray(s, dtype=np.float32) for s in s_list], axis=0)
        s_fused = np.sum(res_w[:, :, None] * s_stack, axis=0).astype(np.float32)
    return z_fused, s_fused, pair_w, res_w


# =============================================================================
# Trunk Payload Serialization (Overflow-Safe)
# =============================================================================


def pack_trunk_payload(
    *,
    donor: str,
    z: np.ndarray,
    s: np.ndarray | None,
    entropy: np.ndarray,
    contact_prob: np.ndarray,
) -> bytes:
    """Serialize one donor trunk payload to pickle-free ``.npz`` bytes.

    Stores ``z`` as float16 when strictly finite in float16 range, otherwise
    float32. Stores ``s`` as float32 so high-norm Mol-1 tensors (~1.3e6) never
    overflow float16.
    """
    z32 = np.asarray(z, dtype=np.float32)
    if not np.isfinite(z32).all():
        raise ValueError(f"{donor}: non-finite values in z")
    fp16_max = float(np.finfo(np.float16).max)
    if z32.size == 0 or float(np.max(np.abs(z32))) <= fp16_max:
        z16 = z32.astype(np.float16)
        z_out = z16 if np.isfinite(z16).all() else z32
    else:
        z_out = z32

    arrays: dict[str, np.ndarray] = {
        "donor": np.array(donor),
        "z": z_out,
        "entropy": np.asarray(entropy, dtype=np.float32),
        "contact_prob": np.asarray(contact_prob, dtype=np.float32),
    }
    if s is not None:
        s32 = np.asarray(s, dtype=np.float32)
        if not np.isfinite(s32).all():
            raise ValueError(f"{donor}: non-finite values in s")
        arrays["s"] = s32

    buffer = BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def unpack_trunk_payload(raw: bytes) -> dict[str, Any]:
    """Deserialize one donor trunk payload produced by ``pack_trunk_payload``."""
    data = _npz_dict(raw)
    return {
        "donor": str(np.asarray(data["donor"]).item()),
        "z": data["z"],
        "s": data.get("s"),
        "entropy": np.asarray(data["entropy"], dtype=np.float32),
        "contact_prob": np.asarray(data["contact_prob"], dtype=np.float32),
    }


# =============================================================================
# PyTorch GPU Alignment, Distogram Entropy, Fusion & AF3 Decode Hook
# =============================================================================


def linear_to_torch(linear: LinearMapNP | None, device: Any) -> dict[str, Any] | None:
    import torch

    if linear is None:
        return None
    return {
        "mu_x": torch.as_tensor(linear.mu_x, dtype=torch.float32, device=device),
        "mu_y": torch.as_tensor(linear.mu_y, dtype=torch.float32, device=device),
        "matrix": torch.as_tensor(linear.matrix, dtype=torch.float32, device=device),
        "scale": float(linear.scale),
    }


def maps_to_torch(
    maps: Mapping[str, Any], src: str, dst: str, device: Any
) -> dict[str, Any]:
    s_source = validate_alignment(maps, src, dst)
    return {
        "z_off": linear_to_torch(maps["z_off"], device),
        "z_diag": linear_to_torch(maps.get("z_diag"), device),
        "s": linear_to_torch(maps.get("s"), device),
        "s_source": s_source,
    }


def apply_linear_torch(x: Any, linear: Mapping[str, Any]) -> Any:
    return linear["mu_y"] + linear["scale"] * (
        (x.float() - linear["mu_x"]) @ linear["matrix"]
    )


def s_features_from_z_torch(z: Any, row_chunk: int = 128) -> Any:
    """Build ``(L, 3*c_z)`` features ``[diag(z), row_mean(z), col_mean(z)]`` in fp32."""
    import torch

    length, c_z = int(z.shape[0]), int(z.shape[-1])
    idx = torch.arange(length, device=z.device)
    diag = z[idx, idx].float()
    row_mean = torch.empty((length, c_z), dtype=torch.float32, device=z.device)
    col_sum = torch.zeros((length, c_z), dtype=torch.float32, device=z.device)
    for start in range(0, length, row_chunk):
        end = min(length, start + row_chunk)
        block = z[start:end].float()
        row_mean[start:end] = block.mean(dim=1)
        col_sum += block.sum(dim=0)
    return torch.cat([diag, row_mean, col_sum / float(length)], dim=-1)


def apply_pair_map_torch(
    z: Any,
    maps: Mapping[str, Any],
    *,
    out_dtype: Any,
    row_chunk: int = 64,
) -> Any:
    """Map donor ``z (L, L, c_src)`` to ``(L, L, c_dst)`` in row chunks on GPU."""
    import torch

    length = int(z.shape[0])
    c_dst = int(maps["z_off"]["matrix"].shape[1])
    z_out = torch.empty((length, length, c_dst), dtype=out_dtype, device=z.device)
    for start in range(0, length, row_chunk):
        end = min(length, start + row_chunk)
        block = z[start:end].float()
        z_out[start:end] = apply_linear_torch(block, maps["z_off"]).to(out_dtype)
    if maps.get("z_diag") is not None:
        idx = torch.arange(length, device=z.device)
        z_out[idx, idx] = apply_linear_torch(z[idx, idx], maps["z_diag"]).to(out_dtype)
    return z_out


def align_trunk_torch(
    *,
    donor: str,
    recipient: str,
    z: Any,
    s: Any,
    maps: Mapping[str, Any] | None,
    out_dtype: Any,
) -> tuple[Any, Any]:
    """Map one donor trunk into recipient space on ``z.device``."""
    need_s = MODEL_SPECS[recipient].c_s is not None
    if donor == recipient:
        return z.to(dtype=out_dtype), (s.float() if need_s and s is not None else None)
    if maps is None:
        raise ValueError(f"{donor}->{recipient} needs an alignment map")
    z_al = apply_pair_map_torch(z, maps, out_dtype=out_dtype)
    if not need_s:
        return z_al, None
    if maps["s_source"] == "z_features":
        s_al = apply_linear_torch(s_features_from_z_torch(z), maps["s"])
    else:
        if s is None:
            raise ValueError(f"{donor}->{recipient}: s map needs native donor s")
        s_al = apply_linear_torch(s, maps["s"])
    return z_al, s_al


def distogram_head_from_module_torch(
    model: Any, model_key: str, *, device: Any
) -> dict[str, Any]:
    """Extract live linear distogram head parameters as fp32 tensors on ``device``."""
    import torch

    head = model.distogram_head
    linear = head.linear if hasattr(head, "linear") else head
    weight = linear.weight.detach().float().cpu().numpy()
    if getattr(linear, "bias", None) is None:
        raw_bias = np.zeros(weight.shape[0], dtype=np.float32)
    else:
        raw_bias = linear.bias.detach().float().cpu().numpy()
    head_np = make_distogram_head_np(model_key, weight, raw_bias)
    return {
        "weight": torch.as_tensor(head_np["weight"], device=device),
        "bias": torch.as_tensor(head_np["bias"], device=device),
        "sym_mode": head_np["sym_mode"],
        "bin_centers": torch.as_tensor(head_np["bin_centers"], device=device),
        "contact_mask": torch.as_tensor(head_np["contact_mask"], device=device),
    }


def load_distogram_head_tensors(npz_bytes: bytes, *, device: Any) -> dict[str, Any]:
    """Load a dumped distogram head ``.npz`` as fp32 PyTorch tensors."""
    import torch

    head_np = load_distogram_head_np(npz_bytes)
    return {
        "weight": torch.as_tensor(head_np["weight"], device=device),
        "bias": torch.as_tensor(head_np["bias"], device=device),
        "sym_mode": head_np["sym_mode"],
        "bin_centers": torch.as_tensor(head_np["bin_centers"], device=device),
        "contact_mask": torch.as_tensor(head_np["contact_mask"], device=device),
    }


def compute_distogram_entropy_torch(
    z: Any, head: Mapping[str, Any], *, row_chunk: int = 128
) -> tuple[Any, Any]:
    """Compute normalized distogram entropy ``H(i, j)`` and ``P(d < 12 A)`` on GPU."""
    import torch
    import torch.nn.functional as F

    length = int(z.shape[0])
    weight, bias = head["weight"], head["bias"]
    sym_mode, contact_mask = head["sym_mode"], head["contact_mask"]
    n_bins = int(weight.shape[0])
    log_n_bins = math.log(float(n_bins))
    raw = torch.empty((length, length, n_bins), dtype=torch.float32, device=z.device)
    w_t = weight.t()
    for start in range(0, length, row_chunk):
        end = min(length, start + row_chunk)
        raw[start:end] = z[start:end].float() @ w_t
    entropy = torch.empty((length, length), dtype=torch.float32, device=z.device)
    contact = torch.empty((length, length), dtype=torch.float32, device=z.device)
    for start in range(0, length, row_chunk):
        end = min(length, start + row_chunk)
        mate = raw[:, start:end].transpose(0, 1)
        if sym_mode == "z_sum":
            logits = raw[start:end] + mate + bias
        elif sym_mode == "sum":
            logits = (raw[start:end] + bias) + (mate + bias)
        elif sym_mode == "mean":
            logits = 0.5 * ((raw[start:end] + bias) + (mate + bias))
        else:
            logits = raw[start:end] + bias
        log_p = F.log_softmax(logits, dim=-1)
        probs = log_p.exp()
        entropy[start:end] = (-(probs * log_p).sum(dim=-1) / log_n_bins).clamp_(
            0.0, 1.0
        )
        contact[start:end] = probs[..., contact_mask].sum(dim=-1).clamp_(0.0, 1.0)
    del raw
    return entropy, contact


def precision_fuse_torch(
    *,
    z_list: list[Any],
    s_list: list[Any],
    entropies: list[Any],
    contact_probs: list[Any],
    temperature: float = 0.15,
    row_chunk: int = 64,
) -> tuple[Any, Any, Any, Any]:
    """Fuse ``K >= 1`` aligned trunks with ``softmax(-H / temperature)`` on GPU.

    Matches ``modal_4x4.py::precision_fuse_torch`` and ``precision_fuse_np``.
    """
    import torch

    k = len(z_list)
    if not (k == len(s_list) == len(entropies) == len(contact_probs)) or k < 1:
        raise ValueError(f"Need >= 1 aligned trunk with matching lists, got {k}")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature}")

    length, c_z = int(z_list[0].shape[0]), int(z_list[0].shape[-1])
    if k == 1:
        pair_w = torch.ones(
            (1, length, length), dtype=torch.float32, device=z_list[0].device
        )
        res_w = torch.ones((1, length), dtype=torch.float32, device=z_list[0].device)
        s_out = None if s_list[0] is None else s_list[0].float().clone()
        return z_list[0].clone(), s_out, pair_w, res_w

    pair_w = torch.softmax(-torch.stack(entropies, dim=0) / float(temperature), dim=0)
    z_fused = torch.empty_like(z_list[0])
    for start in range(0, length, row_chunk):
        end = min(length, start + row_chunk)
        acc = torch.zeros(
            (end - start, length, c_z), dtype=torch.float32, device=pair_w.device
        )
        for i in range(k):
            acc.addcmul_(pair_w[i, start:end, :, None], z_list[i][start:end].float())
        z_fused[start:end] = acc.to(dtype=z_fused.dtype)

    cp_stack = torch.stack(contact_probs, dim=0)
    importance = (pair_w * cp_stack).sum(dim=0)
    importance.fill_diagonal_(0.0)
    row_mass = importance.sum(dim=1)
    has_contacts = row_mass > 1e-12
    safe_mass = torch.where(has_contacts, row_mass, torch.ones_like(row_mass))
    norm_imp = importance / safe_mass[:, None]
    contact_res_w = (pair_w * norm_imp[None, :, :]).sum(dim=2)
    res_w = torch.where(has_contacts[None, :], contact_res_w, pair_w.mean(dim=2))
    res_w = res_w / res_w.sum(dim=0, keepdim=True)
    s_fused = None
    if s_list[0] is not None:
        s_fused = (
            res_w[:, :, None] * torch.stack([s.float() for s in s_list], dim=0)
        ).sum(0)
    return z_fused, s_fused, pair_w, res_w


def prepare_recipient_trunk_torch(
    *,
    recipe: PlatofoldRecipe,
    donor_payloads: Mapping[str, Mapping[str, Any]],
    maps_by_donor: Mapping[str, Mapping[str, Any] | None],
    device: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Align all donor trunks into ``recipe.recipient`` space and fuse on GPU."""
    import torch

    donors = list(recipe.donors)
    first_z = np.asarray(donor_payloads[donors[0]]["z"])
    length = int(first_z.shape[0])
    out_dtype = torch.float32 if length <= FP32_MAX_LEN else torch.bfloat16

    z_al_list: list[Any] = []
    s_al_list: list[Any] = []
    entropies: list[Any] = []
    contacts: list[Any] = []

    for donor in donors:
        payload = donor_payloads[donor]
        z_np = np.asarray(payload["z"])
        if z_np.shape != (length, length, MODEL_SPECS[donor].c_z):
            raise ValueError(
                f"{donor}: z shape {z_np.shape} != ({length}, {length}, {MODEL_SPECS[donor].c_z})"
            )
        z_t = torch.from_numpy(np.ascontiguousarray(z_np)).to(device)
        s_np = payload.get("s")
        s_t = (
            None
            if s_np is None
            else torch.from_numpy(np.ascontiguousarray(s_np)).to(device)
        )
        h_t = torch.from_numpy(
            np.ascontiguousarray(payload["entropy"], dtype=np.float32)
        ).to(device)
        cp_t = torch.from_numpy(
            np.ascontiguousarray(payload["contact_prob"], dtype=np.float32)
        ).to(device)
        entropies.append(h_t)
        contacts.append(cp_t)

        z_al, s_al = align_trunk_torch(
            donor=donor,
            recipient=recipe.recipient,
            z=z_t,
            s=s_t,
            maps=maps_by_donor.get(donor),
            out_dtype=out_dtype,
        )
        z_al_list.append(z_al)
        s_al_list.append(s_al)
        del z_t, s_t

    z_fused, s_fused, pair_w, res_w = precision_fuse_torch(
        z_list=z_al_list,
        s_list=s_al_list,
        entropies=entropies,
        contact_probs=contacts,
        temperature=recipe.temperature,
    )
    diagnostics = {
        "recipe": recipe.name,
        "donors": donors,
        "recipient": recipe.recipient,
        "length": length,
        "temperature": recipe.temperature,
        "recycle_cleanup": recipe.recycle_cleanup,
        "mean_entropy": {d: float(entropies[i].mean()) for i, d in enumerate(donors)},
        "mean_pair_weight": {d: float(pair_w[i].mean()) for i, d in enumerate(donors)},
        "mean_s_weight": {d: float(res_w[i].mean()) for i, d in enumerate(donors)},
    }
    return s_fused, z_fused, diagnostics


def _param_dtype(module: Any, fallback: Any) -> Any:
    params = getattr(module, "parameters", None)
    if params is None:
        return fallback
    first = next(iter(params()), None)
    return fallback if first is None else first.dtype


def _trunk_dtype(model: Any, device: Any, fallback: Any) -> Any:
    import torch

    if getattr(device, "type", str(device)) == "cuda" and torch.is_autocast_enabled(
        "cuda"
    ):
        return torch.bfloat16
    return _param_dtype(getattr(model, "pairformer_stack", None), fallback)


def _af3_trunk_init(
    model: Any, family: str, feat: dict[str, Any], s_inputs: Any
) -> tuple[Any, Any]:
    s_init = model.linear_no_bias_sinit(s_inputs)
    z_init = (
        model.linear_no_bias_zinit1(s_init)[..., None, :]
        + model.linear_no_bias_zinit2(s_init)[..., None, :, :]
    )
    z_init = z_init + model.relative_position_encoding(feat["relp"])
    z_init = z_init + model.linear_no_bias_token_bond(
        feat["token_bonds"].unsqueeze(dim=-1)
    )
    if family == "protenix2" and "constraint_feature" in feat:
        z_constraint = model.constraint_embedder(feat["constraint_feature"])
        if z_constraint is not None:
            z_init = z_init + z_constraint
    return s_init, z_init


def _af3_pairformer(
    model: Any, family: str, s: Any, z: Any, chunk_size: Any
) -> tuple[Any, Any]:
    if family == "mol1":
        return model.pairformer_stack(
            s,
            z,
            pair_mask=None,
            triangle_multiplicative=model._triangle_multiplicative_backend(),
            triangle_attention=model._triangle_attention_backend(),
            inplace_safe=True,
            chunk_size=chunk_size,
            pairmixer_transition_chunk_size=model._pair_transition_chunk_size(
                "trunk_pairmixer_transition_chunk_size", chunk_size
            ),
            pairformer_transition_chunk_size=model._pair_transition_chunk_size(
                "trunk_pairformer_transition_chunk_size", chunk_size
            ),
        )
    return model.pairformer_stack(
        s,
        z,
        pair_mask=None,
        triangle_multiplicative=model.configs.triangle_multiplicative,
        triangle_attention=model.configs.triangle_attention,
        inplace_safe=True,
        chunk_size=chunk_size,
    )


@contextmanager
def af3_trunk_decode_hook(
    model: Any,
    *,
    family: str,
    s_trunk: Any,
    z_trunk: Any,
    recycle_cleanup: int = 1,
) -> Iterator[dict[str, Any]]:
    """Inject fused ``(s, z)`` into Mol-1 or Protenix-v2 with MSA-free recycle."""
    import torch

    if family not in AF3_RECIPIENTS:
        raise ValueError(f"Unsupported recipient family: {family!r}")
    if recycle_cleanup < 0:
        raise ValueError(f"recycle_cleanup must be >= 0, got {recycle_cleanup}")

    info: dict[str, Any] = {
        "called": False,
        "recycle_cleanup": recycle_cleanup,
        "recycle_cleanup_executed": 0,
    }
    orig_fn = model.get_pairformer_output

    def _wrapped(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        feat = (
            kwargs["input_feature_dict"] if "input_feature_dict" in kwargs else args[0]
        )
        chunk_size = kwargs.get("chunk_size")
        if chunk_size is None and len(args) >= 4:
            chunk_size = args[3]
        s_inputs = model.input_embedder(feat, inplace_safe=False, chunk_size=chunk_size)
        n_token = int(s_inputs.shape[-2])
        device = s_inputs.device
        dtype = _trunk_dtype(model, device, s_inputs.dtype)
        s = torch.as_tensor(s_trunk).to(device=device, dtype=dtype).clone()
        z = torch.as_tensor(z_trunk).to(device=device, dtype=dtype).clone()
        if tuple(z.shape[:2]) != (n_token, n_token) or int(s.shape[0]) != n_token:
            raise ValueError(
                f"Fused trunk s={tuple(s.shape)}, z={tuple(z.shape)} != n_token={n_token}"
            )
        t_rec = time.monotonic()
        if recycle_cleanup > 0:
            s_init, z_init = _af3_trunk_init(model, family, feat, s_inputs)
            for _ in range(recycle_cleanup):
                z = z_init + model.linear_no_bias_z_cycle(model.layernorm_z_cycle(z))
                s = s_init + model.linear_no_bias_s(model.layernorm_s(s))
                s, z = _af3_pairformer(model, family, s, z, chunk_size)
                info["recycle_cleanup_executed"] += 1
            del s_init, z_init
        info["recycle_seconds"] = time.monotonic() - t_rec
        info["called"] = True
        return s_inputs, s, z

    model.get_pairformer_output = _wrapped
    try:
        yield info
    finally:
        model.get_pairformer_output = orig_fn


# =============================================================================
# Intra-Ensemble Self-Consensus Ranking (Pure NumPy)
# =============================================================================

_LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)


def _pairwise_ca_lddt(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    chain_ids: np.ndarray | None = None,
    *,
    inclusion_radius: float = 15.0,
    interface_weight: float = 0.5,
) -> float:
    """Symmetric C-alpha lDDT (blending interface lDDT for multimers)."""
    d_a = np.linalg.norm(coords_a[:, None, :] - coords_a[None, :, :], axis=-1)
    d_b = np.linalg.norm(coords_b[:, None, :] - coords_b[None, :, :], axis=-1)
    diff = np.abs(d_a - d_b)
    eye = np.eye(len(coords_a), dtype=bool)

    def _one_dir(
        ref_d: np.ndarray, mask_extra: np.ndarray | None = None
    ) -> float | None:
        mask = (ref_d < inclusion_radius) & (~eye)
        if mask_extra is not None:
            mask = mask & mask_extra
        if not mask.any():
            return None
        d_sel = diff[mask]
        score = sum((d_sel < t).mean() for t in _LDDT_THRESHOLDS) / len(
            _LDDT_THRESHOLDS
        )
        return float(score)

    g_ab = _one_dir(d_a)
    g_ba = _one_dir(d_b)
    global_vals = [v for v in (g_ab, g_ba) if v is not None]
    global_lddt = float(np.mean(global_vals)) if global_vals else 0.0

    if chain_ids is None or len(set(chain_ids.tolist())) < 2:
        return global_lddt

    inter = chain_ids[:, None] != chain_ids[None, :]
    i_ab = _one_dir(d_a, inter)
    i_ba = _one_dir(d_b, inter)
    iface_vals = [v for v in (i_ab, i_ba) if v is not None]
    iface_lddt = float(np.mean(iface_vals)) if iface_vals else 0.0
    return (1.0 - interface_weight) * global_lddt + interface_weight * iface_lddt


def rank_samples_by_consensus(
    ca_list: Sequence[np.ndarray],
    chain_ids: np.ndarray | None = None,
    self_confidences: Sequence[float] | None = None,
    *,
    consensus_weight: float = 1.0,
    confidence_weight: float = 0.0,
) -> list[float]:
    """Score N diffusion samples by pairwise structural self-consensus."""
    n = len(ca_list)
    if n == 0:
        raise ValueError("Need at least one structure sample")
    if n == 1:
        return [float(self_confidences[0]) if self_confidences else 1.0]

    coords = [np.asarray(c, dtype=np.float64) for c in ca_list]
    length = coords[0].shape[0]
    for c in coords:
        if c.shape != (length, 3) or not np.isfinite(c).all():
            raise ValueError(f"Invalid C-alpha array shape {c.shape}")

    sim = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            val = _pairwise_ca_lddt(coords[i], coords[j], chain_ids)
            sim[i, j] = val
            sim[j, i] = val

    total_w = consensus_weight + confidence_weight
    scores: list[float] = []
    for i in range(n):
        cons = float((sim[i].sum() - 1.0) / (n - 1))
        conf = float(self_confidences[i]) if self_confidences is not None else 0.0
        blended = (
            (consensus_weight * cons + confidence_weight * conf) / total_w
            if total_w > 0
            else cons
        )
        scores.append(blended)
    return scores
