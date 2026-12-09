# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""Trunk-only donor extractors for Platofold running in parallel on Modal L40S.

Each extractor runs only its Pairformer / Parcae trunk (skipping diffusion and
confidence heads), computes per-pair distogram entropy ``H(i, j)`` and contact
probability ``P(d < 12 A)`` from the live ``distogram_head``, and returns a
compact ``.npz`` payload via ``pack_trunk_payload``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from modal import Image

from .common import (
    CACHE_VOLUME,
    MODEL_VOLUME,
    TIMEOUT,
    app,
    extract_chain_sequences,
    write_log_line,
)
from .esmfold2 import _fasta_to_esmfold2_input, _load_pinned_esmfold2, esmfold2_image
from .mol1 import MOL1_MODEL_ROOT, mol1_image
from .opendde import OPENDDE_COMMON_ASSETS, _fasta_to_opendde_json
from .protenix2 import (
    _fasta_to_protenix2_json,
    _setup_protenix2_symlinks,
    build_protenix2_configs,
    protenix2_image,
)

# =============================================================================
# Pinned Donor Model Identifiers
# =============================================================================

MOL1_MODEL_NAME = "mol-1-base"
MOL1_CHECKPOINT_PATH = f"{MOL1_MODEL_ROOT}/checkpoint/{MOL1_MODEL_NAME}.pt"

OPENDDE2_MODEL_NAME = "opendde_v2"
OPENDDE2_REVISION = "e37b53cd1a703bb96a51daa48981126721768369"
OPENDDE2_CHECKPOINT_SHA256 = (
    "7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492"
)
OPENDDE2_MODEL_ROOT = Path("/models/opendde") / OPENDDE2_REVISION
OPENDDE2_CHECKPOINT_PATH = OPENDDE2_MODEL_ROOT / "checkpoint" / "opendde_v2.pt"
OPENDDE2_HF_BASE = (
    f"https://huggingface.co/aurekaresearch/OpenDDE/resolve/{OPENDDE2_REVISION}"
)
OPENDDE2_ASSET_MARKER = OPENDDE2_MODEL_ROOT / f"_DOWNLOADED_{OPENDDE2_REVISION}"


class _TrunkCaptured(Exception):
    """Internal control-flow signal raised right after trunk output capture."""


def _download_file(url: str, destination: Path, retries: int = 6) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.partial")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                partial.open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            if partial.exists() and partial.stat().st_size > 0:
                partial.replace(destination)
                return
            raise RuntimeError(f"OpenDDE-v2 asset download was empty: {url}")
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            last_exc = exc
            if partial.exists():
                partial.unlink()
            if attempt + 1 < retries:
                time.sleep(5)
    raise RuntimeError(f"Failed to download {url}: {last_exc}") from last_exc


def _download_opendde2_assets() -> None:
    """Download pinned OpenDDE-v2 weights and common CCD files to ``foldism-models``."""
    expected = [
        OPENDDE2_CHECKPOINT_PATH,
        *(
            OPENDDE2_MODEL_ROOT / "common" / filename
            for filename in OPENDDE_COMMON_ASSETS
        ),
    ]
    if OPENDDE2_ASSET_MARKER.exists() and all(
        path.exists() and path.stat().st_size > 0 for path in expected
    ):
        print(f"[BUILD] OpenDDE-v2 assets present ({OPENDDE2_REVISION})")
        return

    _download_file(
        f"{OPENDDE2_HF_BASE}/checkpoints/v2/opendde_v2.pt",
        OPENDDE2_CHECKPOINT_PATH,
    )
    with OPENDDE2_CHECKPOINT_PATH.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != OPENDDE2_CHECKPOINT_SHA256:
        raise ValueError(
            f"OpenDDE-v2 checkpoint SHA-256 mismatch: {digest} != {OPENDDE2_CHECKPOINT_SHA256}"
        )
    for filename in OPENDDE_COMMON_ASSETS:
        _download_file(
            f"{OPENDDE2_HF_BASE}/common/{filename}",
            OPENDDE2_MODEL_ROOT / "common" / filename,
        )
    OPENDDE2_ASSET_MARKER.touch()
    MODEL_VOLUME.commit()


# =============================================================================
# Donor Trunk Images (Reusing Foldism's Existing Images)
# =============================================================================

_FUSION_FILE = Path(__file__).with_name("platofold_fusion.py")

esmfold2_trunk_image = esmfold2_image.add_local_file(
    _FUSION_FILE, "/opt/foldism/platofold_fusion.py"
)

mol1_trunk_image = mol1_image.add_local_file(
    _FUSION_FILE, "/opt/foldism/platofold_fusion.py"
)

opendde2_trunk_image = (
    Image.from_registry("aurekaresearch/opendde:v2")
    .env(
        {
            "OPENDDE_ROOT_DIR": str(OPENDDE2_MODEL_ROOT),
            "LAYERNORM_TYPE": "torch",
            "MMSEQS_SERVICE_HOST_URL": "DISABLED",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": "/opt/foldism",
        }
    )
    .run_function(
        _download_opendde2_assets,
        volumes={"/models": MODEL_VOLUME},
        timeout=60 * 60,
    )
    .add_local_file(_FUSION_FILE, "/opt/foldism/platofold_fusion.py")
)


# =============================================================================
# Shared Local Trunk Helpers
# =============================================================================


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and key in dst and isinstance(dst[key], dict):
            _deep_update(dst[key], value)
        else:
            dst[key] = deepcopy(value)
    return dst


def build_mol1_configs(
    *,
    input_json_path: str,
    dump_dir: str,
    use_msa: bool = True,
    n_cycle: int = 20,
    n_step: int = 200,
    n_sample: int = 1,
) -> Any:
    """Build deterministic Mol-1 inference configs."""
    from mol.config.base import configs as configs_base
    from mol.config.data import data_configs
    from mol.config.inference import inference_configs
    from mol.config.model_type import model_configs
    from mol.config.parser import parse_configs

    merged = deepcopy({**configs_base, "data": data_configs, **inference_configs})
    _deep_update(merged, model_configs[MOL1_MODEL_NAME])
    arg_str = (
        f"--model_name {MOL1_MODEL_NAME} "
        f"--device cuda "
        f"--dtype bf16 "
        f"--load_checkpoint_path {MOL1_CHECKPOINT_PATH} "
        f"--input_json_path {input_json_path} "
        f"--dump_dir {dump_dir} "
        f"--use_msa {str(use_msa).lower()} "
        f"--use_template false "
        f"--use_rna_msa false "
        f"--msa_pair_as_unpair true "
        f"--need_atom_confidence true "
        f"--sorted_by_ranking_score false "
        f"--deterministic true "
        f"--mc_dropout_apply_rate 0.0 "
        f"--mc_dropout_rate 0.0 "
        f"--model.N_cycle {n_cycle} "
        f"--sample_diffusion.N_step {n_step} "
        f"--sample_diffusion.N_sample {n_sample}"
    )
    return parse_configs(configs=merged, arg_str=arg_str, fill_required_with_null=True)


def build_opendde2_configs(
    *,
    input_json_path: str,
    dump_dir: str,
    use_msa: bool = True,
    n_cycle: int = 10,
    n_step: int = 200,
    n_sample: int = 1,
) -> Any:
    """Build deterministic OpenDDE-v2 inference configs."""
    from opendde.config.inference import build_inference_config

    arg_str = (
        f"--model_name {OPENDDE2_MODEL_NAME} "
        f"--load_checkpoint_path {OPENDDE2_CHECKPOINT_PATH} "
        f"--input_json_path {input_json_path} "
        f"--dump_dir {dump_dir} "
        f"--device cuda "
        f"--dtype bf16 "
        f"--use_msa {str(use_msa).lower()} "
        f"--use_template false "
        f"--use_rna_msa false "
        f"--msa_pair_as_unpair true "
        f"--need_atom_confidence true "
        f"--sorted_by_ranking_score false "
        f"--deterministic true "
        f"--model.N_cycle {n_cycle} "
        f"--sample_diffusion.N_step {n_step} "
        f"--sample_diffusion.N_sample {n_sample}"
    )
    return build_inference_config(
        arg_str=arg_str, model_name=OPENDDE2_MODEL_NAME, fill_required_with_null=True
    )


def extract_af3_trunk_from_runner(
    runner: Any,
    data: Any,
    donor: str,
) -> dict[str, Any]:
    """Run only ``get_pairformer_output`` on an AF3-family runner and compute distogram entropy."""
    if "/opt/foldism" not in sys.path:
        sys.path.insert(0, "/opt/foldism")
    from platofold_fusion import (
        compute_distogram_physical_stats_torch,
        distogram_head_from_module_torch,
    )

    model = runner.model
    captured: dict[str, Any] = {}
    orig_fn = model.get_pairformer_output

    def _capture(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        _s_inputs, s_t, z_t = orig_fn(*args, **kwargs)
        head = distogram_head_from_module_torch(model, donor, device=z_t.device)
        sigma_t, contact_t, entropy_t = compute_distogram_physical_stats_torch(
            z_t, head
        )
        captured["z"] = z_t.detach().float().cpu().numpy()
        captured["s"] = s_t.detach().float().cpu().numpy()
        captured["sigma_d"] = sigma_t.detach().float().cpu().numpy()
        captured["entropy"] = entropy_t.detach().float().cpu().numpy()
        captured["contact_prob"] = contact_t.detach().float().cpu().numpy()
        raise _TrunkCaptured

    model.get_pairformer_output = _capture
    try:
        runner.predict(data)
    except _TrunkCaptured:
        pass
    finally:
        model.get_pairformer_output = orig_fn

    if "z" not in captured:
        raise RuntimeError(f"{donor}: trunk capture hook did not execute")
    captured["donor"] = donor
    return captured


# =============================================================================
# Modal Trunk Extractor Functions (Parallel on L40S)
# =============================================================================

_TRUNK_VOLUMES = {"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME}


@app.function(
    image=esmfold2_trunk_image,
    gpu="L40S",
    cpu=6,
    memory=49_152,
    timeout=TIMEOUT * 60,
    scaledown_window=120,
    volumes=_TRUNK_VOLUMES,
)
def esmfold2_trunk(
    *,
    input_str: str,
    input_name: str = "input",
    seed: int = 42,
    use_msa: bool = True,
    pair_msa: bool = True,
    msa_result: dict[str, Any] | None = None,
    job_id: str | None = None,
) -> bytes:
    """Run ESMFold2 Parcae trunk only and return packed ``(z, entropy, contact_prob)``."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import inspect

    from esm.models.esmfold2 import ESMFold2InputBuilder

    if "/opt/foldism" not in sys.path:
        sys.path.insert(0, "/opt/foldism")
    from platofold_fusion import (
        compute_distogram_physical_stats_torch,
        distogram_head_from_module_torch,
        pack_trunk_payload,
    )

    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()
    t0 = time.monotonic()
    chains = extract_chain_sequences(input_str)
    total_len = sum(len(seq) for seq in chains)

    model = _load_pinned_esmfold2()
    model.set_chunk_size(64 if (use_msa or total_len > 256) else None)
    spi = _fasta_to_esmfold2_input(
        input_str, msa_result=msa_result if use_msa else None, pair_msa=pair_msa
    )

    captured: dict[str, Any] = {}

    def _coda_hook(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
        z_t = output[0] if isinstance(output, tuple) else output
        if z_t.ndim == 4:
            z_t = z_t[0]
        head = distogram_head_from_module_torch(model, "esmfold2", device=z_t.device)
        sigma_t, contact_t, entropy_t = compute_distogram_physical_stats_torch(
            z_t, head
        )
        captured["z"] = z_t.detach().float().cpu().numpy()
        captured["sigma_d"] = sigma_t.detach().float().cpu().numpy()
        captured["entropy"] = entropy_t.detach().float().cpu().numpy()
        captured["contact_prob"] = contact_t.detach().float().cpu().numpy()
        raise _TrunkCaptured

    builder = ESMFold2InputBuilder()
    accepted = inspect.signature(builder.fold).parameters
    fold_kwargs: dict[str, Any] = {
        "num_loops": 3,
        "num_sampling_steps": 1,
        "num_diffusion_samples": 1,
        "seed": seed,
        "complex_id": input_name,
    }
    for opt_key, opt_val in (
        ("lm_dropout", 0.0),
        ("msa_max_depth", None),
        ("msa_column_mask_rate", 0.0),
    ):
        if opt_key in accepted:
            fold_kwargs[opt_key] = opt_val

    handle = model.parcae_coda.register_forward_hook(_coda_hook)
    try:
        builder.fold(model, spi, **fold_kwargs)
    except _TrunkCaptured:
        pass
    finally:
        handle.remove()

    if "z" not in captured:
        raise RuntimeError("ESMFold2 trunk capture hook did not execute")

    elapsed = time.monotonic() - t0
    write_log_line(
        job_id,
        "platofold_logs",
        f"[esmfold2_trunk] Done L={total_len} in {elapsed:.1f}s",
        "platofold",
    )
    return pack_trunk_payload(
        donor="esmfold2",
        z=captured["z"],
        s=None,
        sigma_d=captured["sigma_d"],
        entropy=captured["entropy"],
        contact_prob=captured["contact_prob"],
    )


@app.function(
    image=protenix2_image,
    gpu="L40S",
    cpu=6,
    memory=49_152,
    timeout=TIMEOUT * 60,
    scaledown_window=120,
    volumes=_TRUNK_VOLUMES,
)
def protenix2_trunk(
    *,
    input_str: str,
    input_name: str = "input",
    seed: int = 42,
    use_msa: bool = True,
    pair_msa: bool = True,
    msa_result: dict[str, Any] | None = None,
    job_id: str | None = None,
) -> bytes:
    """Run Protenix-v2 10-cycle Pairformer trunk only and return packed payload."""
    import torch
    from protenix.data.inference.infer_dataloader import InferenceDataset
    from protenix.utils.seed import seed_everything
    from runner.inference import InferenceRunner, update_inference_configs

    if "/opt/foldism" not in sys.path:
        sys.path.insert(0, "/opt/foldism")
    from platofold_fusion import pack_trunk_payload

    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()
    _setup_protenix2_symlinks()

    t0 = time.monotonic()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        input_path = root / "input.json"
        input_path.write_text(
            _fasta_to_protenix2_json(
                input_str,
                input_name,
                msa_result if use_msa else None,
                root / "msas",
                pair_msa=pair_msa,
            )
        )
        configs = build_protenix2_configs(
            input_json_path=str(input_path),
            dump_dir=str(root / "out"),
            use_msa=use_msa,
            n_cycle=10,
            n_step=1,
            n_sample=1,
        )
        runner = InferenceRunner(configs)
        data, _atom_array, err = InferenceDataset(configs=configs)[0]
        if err:
            raise RuntimeError(f"Protenix-v2 featurization failed: {err}")
        n_token = int(data["N_token"].item())
        configs = update_inference_configs(configs, n_token)
        runner.update_model_configs(configs)
        runner.model.N_cycle = 10
        seed_everything(seed=seed, deterministic=True)
        torch.use_deterministic_algorithms(True, warn_only=True)
        captured = extract_af3_trunk_from_runner(runner, data, "protenix2")

    elapsed = time.monotonic() - t0
    write_log_line(
        job_id,
        "platofold_logs",
        f"[protenix2_trunk] Done L={captured['z'].shape[0]} in {elapsed:.1f}s",
        "platofold",
    )
    return pack_trunk_payload(
        donor="protenix2",
        z=captured["z"],
        s=captured["s"],
        sigma_d=captured["sigma_d"],
        entropy=captured["entropy"],
        contact_prob=captured["contact_prob"],
    )


@app.function(
    image=mol1_trunk_image,
    gpu="L40S",
    cpu=6,
    memory=65_536,
    timeout=TIMEOUT * 60,
    scaledown_window=120,
    volumes=_TRUNK_VOLUMES,
)
def mol1_trunk(
    *,
    input_str: str,
    input_name: str = "input",
    seed: int = 42,
    use_msa: bool = True,
    pair_msa: bool = True,
    msa_result: dict[str, Any] | None = None,
    job_id: str | None = None,
) -> bytes:
    """Run Mol-1 20-cycle Pairformer trunk only and return packed payload."""
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    os.environ.setdefault("MMSEQS_SERVICE_HOST_URL", "DISABLED")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from mol.data.inference.infer_dataloader import InferenceDataset
    from mol.runner.inference import InferenceRunner, update_inference_configs
    from mol.utils.seed import seed_everything

    if "/opt/foldism" not in sys.path:
        sys.path.insert(0, "/opt/foldism")
    from platofold_fusion import pack_trunk_payload

    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()

    t0 = time.monotonic()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        input_path = root / "input.json"
        input_path.write_text(
            _fasta_to_opendde_json(
                input_str,
                input_name,
                seed,
                msa_result if use_msa else None,
                root / "msas",
                pair_msa=pair_msa,
            )
        )
        configs = build_mol1_configs(
            input_json_path=str(input_path),
            dump_dir=str(root / "out"),
            use_msa=use_msa,
            n_cycle=20,
            n_step=1,
            n_sample=1,
        )
        runner = InferenceRunner(configs)
        data, _atom_array, err = InferenceDataset(configs=configs)[0]
        if err:
            raise RuntimeError(f"Mol-1 featurization failed: {err}")
        n_token = int(data["N_token"].item())
        configs = update_inference_configs(configs, n_token)
        runner.update_model_configs(configs)
        runner.model.N_cycle = 20
        seed_everything(seed=seed, deterministic=True)
        torch.use_deterministic_algorithms(True, warn_only=True)
        captured = extract_af3_trunk_from_runner(runner, data, "mol1")

    elapsed = time.monotonic() - t0
    write_log_line(
        job_id,
        "platofold_logs",
        f"[mol1_trunk] Done L={captured['z'].shape[0]} in {elapsed:.1f}s",
        "platofold",
    )
    return pack_trunk_payload(
        donor="mol1",
        z=captured["z"],
        s=captured["s"],
        sigma_d=captured["sigma_d"],
        entropy=captured["entropy"],
        contact_prob=captured["contact_prob"],
    )


@app.function(
    image=opendde2_trunk_image,
    gpu="L40S",
    cpu=6,
    memory=65_536,
    timeout=TIMEOUT * 60,
    scaledown_window=120,
    volumes=_TRUNK_VOLUMES,
)
def opendde2_trunk(
    *,
    input_str: str,
    input_name: str = "input",
    seed: int = 42,
    use_msa: bool = True,
    pair_msa: bool = True,
    msa_result: dict[str, Any] | None = None,
    job_id: str | None = None,
) -> bytes:
    """Run OpenDDE-v2 10-cycle Pairformer trunk only and return packed payload."""
    import torch
    from opendde.config.inference import apply_runtime_compatibility
    from opendde.data.inference.featurizer import InferenceFeaturizer
    from opendde.utils.seed import seed_everything
    from runner.inference import InferenceRunner

    if "/opt/foldism" not in sys.path:
        sys.path.insert(0, "/opt/foldism")
    from platofold_fusion import pack_trunk_payload

    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()
    os.environ["OPENDDE_ROOT_DIR"] = str(OPENDDE2_MODEL_ROOT)
    if not OPENDDE2_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing OpenDDE-v2 checkpoint: {OPENDDE2_CHECKPOINT_PATH}"
        )

    t0 = time.monotonic()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        input_path = root / "input.json"
        input_json = _fasta_to_opendde_json(
            input_str,
            input_name,
            seed,
            msa_result if use_msa else None,
            root / "msas",
            pair_msa=pair_msa,
        )
        input_path.write_text(input_json)
        job = json.loads(input_json)[0]
        configs = build_opendde2_configs(
            input_json_path=str(input_path),
            dump_dir=str(root / "out"),
            use_msa=use_msa,
            n_cycle=10,
            n_step=1,
            n_sample=1,
        )
        runner = InferenceRunner(configs)
        configs = apply_runtime_compatibility(configs, runner.device)
        runner.configs = configs
        runner.model.configs = configs
        runner.model.N_cycle = 10
        seed_everything(seed=seed, deterministic=True)
        data, _atom_array = InferenceFeaturizer(configs).featurize(job)
        data["input_feature_dict"]["inference_seed"] = torch.tensor(
            seed, dtype=torch.long
        )
        torch.use_deterministic_algorithms(True, warn_only=True)
        captured = extract_af3_trunk_from_runner(runner, data, "opendde2")

    elapsed = time.monotonic() - t0
    write_log_line(
        job_id,
        "platofold_logs",
        f"[opendde2_trunk] Done L={captured['z'].shape[0]} in {elapsed:.1f}s",
        "platofold",
    )
    return pack_trunk_payload(
        donor="opendde2",
        z=captured["z"],
        s=captured["s"],
        sigma_d=captured["sigma_d"],
        entropy=captured["entropy"],
        contact_prob=captured["contact_prob"],
    )


DONOR_TRUNK_FUNCTIONS: dict[str, Any] = {
    "esmfold2": esmfold2_trunk,
    "protenix2": protenix2_trunk,
    "mol1": mol1_trunk,
    "opendde2": opendde2_trunk,
}
