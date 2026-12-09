# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""Apache 2.0 Protenix-v2 backend on Modal with Foldism confidence scoring."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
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
    fasta_iter,
    protenix2_cache_key,
    write_log_line,
    write_paired_a3ms,
)
from .opendde import _restore_query_sequence

PROTENIX2_PACKAGE_VERSION = "2.0.0"
PROTENIX2_MODEL_NAME = "protenix-v2"
PROTENIX2_VOLUME_DIR = "/models/protenix_data"
PROTENIX2_CHECKPOINT_DIR = f"{PROTENIX2_VOLUME_DIR}/checkpoint"
PROTENIX2_CCD_DIR = f"{PROTENIX2_VOLUME_DIR}/ccd_cache"
PROTENIX2_CHECKPOINT_PATH = f"{PROTENIX2_CHECKPOINT_DIR}/{PROTENIX2_MODEL_NAME}.pt"
PROTENIX2_MARKER = Path(f"{PROTENIX2_VOLUME_DIR}/_DOWNLOADED_{PROTENIX2_MODEL_NAME}")
PROTENIX2_OFFICIAL_BASE = "https://protenix.tos-cn-beijing.volces.com"

PROTENIX2_ASSETS: tuple[tuple[str, str], ...] = (
    (f"checkpoint/{PROTENIX2_MODEL_NAME}.pt", f"checkpoint/{PROTENIX2_MODEL_NAME}.pt"),
    ("common/components.cif", "ccd_cache/components.cif"),
    ("common/components.cif.rdkit_mol.pkl", "ccd_cache/components.cif.rdkit_mol.pkl"),
    ("common/clusters-by-entity-40.txt", "ccd_cache/clusters-by-entity-40.txt"),
    ("common/obsolete_release_date.csv", "ccd_cache/obsolete_release_date.csv"),
)


def _setup_protenix2_symlinks() -> Path:
    """Link Protenix-v2 hardcoded ``/root/{checkpoint,common}`` paths to ``/models``."""
    volume_data = Path(PROTENIX2_VOLUME_DIR)
    (volume_data / "checkpoint").mkdir(parents=True, exist_ok=True)
    (volume_data / "ccd_cache").mkdir(parents=True, exist_ok=True)
    for link, target in (
        (Path("/root/checkpoint"), volume_data / "checkpoint"),
        (Path("/root/common"), volume_data / "ccd_cache"),
    ):
        if link.is_symlink():
            if link.readlink() == target:
                continue
            link.unlink()
        elif link.exists():
            shutil.rmtree(link)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
    return volume_data


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.partial")
    subprocess.run(
        [
            "curl",
            "-fL",
            "--retry",
            "6",
            "--retry-delay",
            "5",
            "--output",
            str(partial),
            url,
        ],
        check=True,
    )
    if not partial.exists() or partial.stat().st_size == 0:
        raise RuntimeError(f"Protenix-v2 asset download was empty: {url}")
    partial.replace(destination)


def _download_protenix2_assets() -> None:
    """Cache Protenix-v2 checkpoint and CCD files on ``foldism-models``."""
    volume_data = _setup_protenix2_symlinks()
    expected = [volume_data / local_rel for _, local_rel in PROTENIX2_ASSETS]
    if PROTENIX2_MARKER.exists() and all(
        path.exists() and path.stat().st_size > 0 for path in expected
    ):
        print(f"[BUILD] Protenix-v2 assets present ({PROTENIX2_MODEL_NAME})")
        return

    mirror_base = os.environ.get("PROTENIX_MIRROR_BASE_URL", "").rstrip("/")
    for remote_rel, local_rel in PROTENIX2_ASSETS:
        dest = volume_data / local_rel
        if dest.exists() and dest.stat().st_size > 0:
            continue
        if mirror_base:
            url = f"{mirror_base}/{Path(remote_rel).name}"
        else:
            url = f"{PROTENIX2_OFFICIAL_BASE}/{remote_rel}"
        print(f"[BUILD] Downloading {dest.name} from {url}...")
        _download_file(url, dest)

    PROTENIX2_MARKER.touch()
    MODEL_VOLUME.commit()


protenix2_image = (
    Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "wget", "curl", "clang")
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "LAYERNORM_TYPE": "torch",
            "MMSEQS_SERVICE_HOST_URL": "DISABLED",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONPATH": "/opt/foldism",
        }
    )
    .pip_install(
        f"protenix=={PROTENIX2_PACKAGE_VERSION}",
        "gemmi>=0.6.7",
        "numpy",
    )
    .run_function(
        _download_protenix2_assets,
        volumes={"/models": MODEL_VOLUME},
        timeout=60 * 60,
    )
    .add_local_file(
        Path(__file__).with_name("confidence.py"),
        "/opt/foldism/confidence.py",
    )
    .add_local_file(
        Path(__file__).with_name("platofold_fusion.py"),
        "/opt/foldism/platofold_fusion.py",
    )
)


def _fasta_to_protenix2_json(
    fasta_str: str,
    name: str,
    msa_result: dict[str, Any] | None,
    msa_dir: Path,
    *,
    pair_msa: bool = True,
) -> str:
    """Convert a protein-only FASTA to a Protenix-v2 inference JSON job."""
    chain_sequences = extract_chain_sequences(fasta_str)
    fasta_records = list(fasta_iter(fasta_str))
    if len(chain_sequences) != len(fasta_records):
        raise ValueError("Protenix-v2 accepts protein-only FASTA inputs")
    if not chain_sequences:
        raise ValueError("Protenix-v2 input contains no protein chains")

    unpaired = (msa_result or {}).get("unpaired", {})
    paired_paths: dict[int, Path] = {}
    paired_dir = (msa_result or {}).get("paired_dir")
    if (
        msa_result is not None
        and pair_msa
        and paired_dir
        and len(chain_sequences) > 1
    ):
        paired_paths = write_paired_a3ms(
            Path(paired_dir) / "pair.a3m", chain_sequences, msa_dir
        )

    sequences: list[dict[str, Any]] = []
    for index, sequence in enumerate(chain_sequences):
        chain: dict[str, Any] = {"sequence": sequence, "count": 1}
        if msa_result is not None:
            source_dir = unpaired.get(sequence)
            if not source_dir:
                raise ValueError(f"Missing unpaired MSA for protein chain {index}")
            source = Path(source_dir) / "merged.a3m"
            destination = msa_dir / f"chain_{index}.a3m"
            _restore_query_sequence(source, destination, sequence)
            chain["unpairedMsaPath"] = str(destination)
            if index in paired_paths:
                chain["pairedMsaPath"] = str(paired_paths[index])
        sequences.append({"proteinChain": chain})
    return json.dumps([{"name": name, "sequences": sequences}], indent=2)


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and key in dst and isinstance(dst[key], dict):
            _deep_update(dst[key], value)
        else:
            dst[key] = deepcopy(value)
    return dst


def build_protenix2_configs(
    *,
    input_json_path: str,
    dump_dir: str,
    use_msa: bool = True,
    n_cycle: int = 10,
    n_step: int = 200,
    n_sample: int = 1,
) -> Any:
    """Build deterministic Protenix-v2 inference configs."""
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config.config import parse_configs

    merged = deepcopy({**configs_base, "data": data_configs, **inference_configs})
    _deep_update(merged, model_configs[PROTENIX2_MODEL_NAME])
    arg_str = (
        f"--model_name {PROTENIX2_MODEL_NAME} "
        f"--load_checkpoint_dir {PROTENIX2_CHECKPOINT_DIR} "
        f"--input_json_path {input_json_path} "
        f"--dump_dir {dump_dir} "
        f"--use_msa {str(use_msa).lower()} "
        f"--use_template false "
        f"--use_rna_msa false "
        f"--msa_pair_as_unpair true "
        f"--need_atom_confidence true "
        f"--sorted_by_ranking_score false "
        f"--deterministic true "
        f"--enable_diffusion_shared_vars_cache true "
        f"--enable_efficient_fusion true "
        f"--enable_tf32 true "
        f"--mc_dropout_apply_rate 0.0 "
        f"--model.N_cycle {n_cycle} "
        f"--sample_diffusion.N_step {n_step} "
        f"--sample_diffusion.N_sample {n_sample}"
    )
    return parse_configs(configs=merged, arg_str=arg_str, fill_required_with_null=True)


@app.function(
    image=protenix2_image,
    gpu="L40S",
    cpu=6,
    memory=49_152,
    timeout=TIMEOUT * 60,
    scaledown_window=60,
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def protenix2_predict(
    params: dict[str, Any], overwrite: bool = False, job_id: str | None = None
) -> list:
    """Run Protenix-v2 standalone prediction with shared Foldism MSAs."""
    from .confidence import cache_supports, downloadable, finalize_native_outputs

    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()
    _setup_protenix2_symlinks()

    active = bool(
        params.get("calculate_actifptm", True)
        or params.get("download_confidence_data", True)
    )
    download_arrays = bool(params.get("download_confidence_data", True))
    cache_key = protenix2_cache_key(params)
    cache_path = Path("/cache/protenix2") / cache_key
    marker = cache_path / "_COMPLETE"
    if (
        marker.exists()
        and not overwrite
        and cache_supports(cache_path, active, download_arrays)
    ):
        write_log_line(
            job_id, "protenix2_logs", f"[protenix2] Cache HIT: {cache_key}", "protenix2"
        )
        return [
            (path.relative_to(cache_path), path.read_bytes())
            for path in cache_path.rglob("*")
            if path.is_file() and downloadable(path)
        ]

    use_msa = bool(params.get("use_msa", True))
    pair_msa = bool(params.get("pair_msa", True))
    msa_result = params.get("msa_result") if use_msa else None
    if use_msa and not msa_result:
        raise ValueError("Protenix-v2 requires shared MSAs when Use MSA is enabled")

    msa_label = (
        ("paired+unpaired" if pair_msa and (msa_result or {}).get("paired_dir") else "unpaired")
        if use_msa
        else "disabled"
    )
    write_log_line(
        job_id,
        "protenix2_logs",
        f"[protenix2] Cache MISS: {cache_key} (MSA: {msa_label})",
        "protenix2",
    )

    with TemporaryDirectory() as directory:
        root = Path(directory)
        input_path, output = root / "input.json", root / "out"
        input_path.write_text(
            _fasta_to_protenix2_json(
                params["input_str"],
                params.get("input_name", "input"),
                msa_result,
                root / "msas",
                pair_msa=pair_msa,
            )
        )
        command = [
            sys.executable,
            "/opt/foldism/confidence.py",
            "protenix2",
            "pred",
            "--input",
            str(input_path),
            "--out_dir",
            str(output),
            "--model_name",
            PROTENIX2_MODEL_NAME,
            "--seeds",
            str(params.get("seed", 42)),
            "--sample",
            str(params.get("num_samples", 1)),
            "--step",
            str(params.get("num_steps", 200)),
            "--cycle",
            str(params.get("num_cycles", 10)),
            "--use_msa",
            str(use_msa).lower(),
            "--use_template",
            "false",
            "--use_rna_msa",
            "false",
            "--need_atom_confidence",
            "true",
        ]
        environment = {
            **os.environ,
            "FOLDISM_ACTIFPTM": "1" if active else "0",
            "FOLDISM_CONFIDENCE_DIR": str(output) if download_arrays else "",
            "LAYERNORM_TYPE": "torch",
            "MMSEQS_SERVICE_HOST_URL": "DISABLED",
        }
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            write_log_line(job_id, "protenix2_logs", line.rstrip(), "protenix2")
        if process.wait():
            raise RuntimeError("Protenix-v2 inference failed; see job log")

        finalize_native_outputs(
            output, extract_chain_sequences(params["input_str"]), active
        )
        outputs = [
            (path.relative_to(output), path.read_bytes())
            for path in output.rglob("*")
            if path.is_file() and downloadable(path)
        ]
        for relative, payload in outputs:
            destination = cache_path / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
        if download_arrays and not cache_supports(cache_path, True, True):
            raise ValueError(
                "Requested confidence arrays are missing from Protenix-v2 outputs"
            )
        marker.touch()
        CACHE_VOLUME.commit()
        return outputs
