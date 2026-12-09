# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""Native CUDA (`cf-af3 --trunk-only`) donor trunk extraction for Platofold."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .colabfold_cuda import (
    COLABFOLD_CUDA_ROOT,
    COLABFOLD_CUDA_RUNTIME,
    COLABFOLD_CUDA_WEIGHTS_DIR,
    ensure_weights_present,
    run_binary,
)

OPENDDE2_REVISION = COLABFOLD_CUDA_RUNTIME
OPENDDE2_CHECKPOINT_SHA256 = COLABFOLD_CUDA_RUNTIME

# Map Platofold donor/recipient keys to cf-af3 --model names and default passes.
CF_AF3_DONOR_MODELS: dict[str, tuple[str, int]] = {
    "mol1": ("mol1", 20),
    "protenix2": ("protenix2", 10),
    "opendde2": ("opendde_v2", 10),
}

DISTOGRAM_BIN_SPECS: dict[str, tuple[float, float, int]] = {
    "protenix2": (2.3125, 21.6875, 64),
    "mol1": (2.3125, 21.6875, 64),
    "opendde2": (2.25, 25.75, 96),
}


def distogram_stats_from_probs_np(
    probs: Any,
    donor: str,
    chain_ids: Any,
    *,
    top_k_inter: int = 128,
) -> tuple[Any, Any, float]:
    """Compute physical distance std `sigma_d` (A), contact_prob (<12 A), and global sharpness."""
    import numpy as np

    from .platofold_fusion import compute_global_interface_sharpness_np

    lo, hi, n_bins = DISTOGRAM_BIN_SPECS[donor]
    p = np.asarray(probs, dtype=np.float32)
    if p.shape[-1] != n_bins:
        raise ValueError(f"{donor}: expected {n_bins} distogram bins, got {p.shape[-1]}")
    width = (hi - lo) / float(n_bins)
    centers = np.linspace(lo, hi - width, n_bins, dtype=np.float32) + 0.5 * width
    contact_mask = (centers < 12.0).astype(np.float32)
    centers_clamped = np.minimum(centers, 22.0).astype(np.float32)

    mu = np.tensordot(p, centers_clamped, axes=([-1], [0]))
    var = np.sum(
        p * np.square(centers_clamped[None, None, :] - mu[..., None]), axis=-1
    )
    sigma_d = np.sqrt(np.maximum(var, 1e-6)).astype(np.float32)
    contact = np.clip(
        np.tensordot(p, contact_mask, axes=([-1], [0])), 0.0, 1.0
    ).astype(np.float32)
    global_conf = compute_global_interface_sharpness_np(
        sigma_d, contact, chain_ids, top_k=top_k_inter
    )
    return sigma_d, contact, global_conf


def extract_donor_trunk_local(
    *,
    donor: str,
    chain_sequences: list[str],
    a3m_arg: str | None,
    paired_arg: str | None,
    seed: int,
    work_dir: Path,
    chain_ids: Any,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Run `cf-af3 --trunk-only --save-embeddings --save-distogram` for one donor."""
    import numpy as np

    if donor not in CF_AF3_DONOR_MODELS:
        raise ValueError(
            f"Platofold CUDA supports donors {sorted(CF_AF3_DONOR_MODELS)}, got {donor!r}"
        )
    cf_model, num_passes = CF_AF3_DONOR_MODELS[donor]
    ensure_weights_present(cf_model)
    work_dir.mkdir(parents=True, exist_ok=True)

    out_pdb = work_dir / f"trunk_{donor}.pdb"
    cmd = [
        f"{COLABFOLD_CUDA_ROOT}/cf-af3",
        f"--model={cf_model}",
        f"--sequence={':'.join(chain_sequences)}",
        f"--recycles={max(0, num_passes - 1)}",
        f"--seed={seed}",
        "--save-embeddings",
        "--save-distogram",
        "--trunk-only",
        f"--weights-dir={COLABFOLD_CUDA_WEIGHTS_DIR}",
        f"--out={out_pdb}",
    ]
    if a3m_arg:
        cmd.append(f"--a3m={a3m_arg}")
    if paired_arg:
        cmd.append(f"--paired-a3m={paired_arg}")

    dt, _out = run_binary(
        cmd, job_id=job_id, log_key="platofold_logs", method_name="platofold"
    )
    base = str(out_pdb.with_suffix(""))
    s_path = Path(f"{base}_single_embeddings.npy")
    z_path = Path(f"{base}_pair_embeddings.npy")
    d_path = Path(f"{base}_distogram.npy")

    s_arr = np.load(s_path).astype(np.float32, copy=False)
    z_arr = np.load(z_path).astype(np.float32, copy=False)
    d_arr = np.load(d_path).astype(np.float32, copy=False)
    sigma_d, contact_prob, global_conf = distogram_stats_from_probs_np(
        d_arr, donor, chain_ids
    )
    # Free large .npy files immediately from tmpfs
    for p in (s_path, z_path, d_path):
        if p.exists():
            p.unlink()

    return {
        "donor": donor,
        "s": s_arr,
        "z": z_arr,
        "sigma_d": sigma_d,
        "contact_prob": contact_prob,
        "global_iface_conf": global_conf,
        "extract_seconds": round(dt, 3),
    }
