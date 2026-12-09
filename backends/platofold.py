# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""Platofold multi-trunk latent-fusion backend on Modal.

Runs donor Pairformer trunks (Mol-1, Protenix-v2, OpenDDE-v2) in parallel on L40S,
fits a training-free linear alignment directly on the current protein (<4 ms, no
saved alignment maps), weights donors by physical distance spread (A) and interface
sharpness, and decodes all 7 Model-Dropout subsets through one Protenix-v2 decoder.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from modal import Image

from .common import (
    CACHE_VOLUME,
    MODEL_VOLUME,
    TIMEOUT,
    app,
    extract_chain_sequences,
    fasta_iter,
    platofold_cache_key,
    write_log_line,
)
from .opendde import _fasta_to_opendde_json
from .platofold_trunks import (
    DONOR_TRUNK_FUNCTIONS,
    build_mol1_configs,
    extract_af3_trunk_from_runner,
    mol1_trunk_image,
)
from .protenix2 import (
    _fasta_to_protenix2_json,
    _setup_protenix2_symlinks,
    build_protenix2_configs,
    protenix2_image,
)

if TYPE_CHECKING:
    from .platofold_fusion import PlatofoldRecipe

# =============================================================================
# Alignment Map Configuration
# =============================================================================

PLATOFOLD_MAPS_REPO = os.environ.get("PLATOFOLD_MAPS_REPO", "hgbrian/platofold-maps")
PLATOFOLD_MAPS_HF_REF = os.environ.get("PLATOFOLD_MAPS_HF_REF", "main")
PLATOFOLD_MAPS_REVISION = os.environ.get("PLATOFOLD_MAPS_REVISION", "v1")
PLATOFOLD_MAPS_ROOT = Path("/models/platofold") / PLATOFOLD_MAPS_REVISION
PLATOFOLD_CACHE_ROOT = Path("/cache/platofold")


def _download_map_file(rel_path: str, destination: Path) -> None:
    url = (
        f"https://huggingface.co/{PLATOFOLD_MAPS_REPO}/resolve/"
        f"{PLATOFOLD_MAPS_HF_REF}/{rel_path}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.partial")
    for attempt in range(4):
        try:
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                partial.open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            if partial.exists() and partial.stat().st_size > 0:
                partial.replace(destination)
                return
        except (urllib.error.URLError, OSError):
            pass
        if partial.exists():
            partial.unlink()
        if attempt + 1 < 4:
            time.sleep(3)
    raise FileNotFoundError(
        f"Platofold alignment map not found at {destination} and failed to fetch "
        f"{url}. Upload the ridge maps to Hugging Face ({PLATOFOLD_MAPS_REPO}) or "
        f"seed the Modal volume with: modal volume put foldism-models "
        f"<local_dir>/{rel_path} /platofold/{PLATOFOLD_MAPS_REVISION}/{rel_path}"
    )


def ensure_platofold_maps(
    recipe: PlatofoldRecipe, maps_root: Path | None = None
) -> dict[str, Path]:
    """Ensure every ridge alignment file needed by ``recipe`` is present and verified."""
    from .platofold_fusion import (
        PLATOFOLD_MAP_SHA256,
        required_alignment_files,
        verify_file_sha256,
    )

    root = maps_root or PLATOFOLD_MAPS_ROOT
    paths: dict[str, Path] = {}
    downloaded = False
    for rel_path in required_alignment_files(recipe):
        donor = Path(rel_path).name.split("_to_")[0]
        destination = root / rel_path
        expected_sha = PLATOFOLD_MAP_SHA256.get(rel_path)
        if not destination.is_file():
            _download_map_file(rel_path, destination)
            downloaded = True
        if expected_sha is not None:
            verify_file_sha256(destination, expected_sha)
        paths[donor] = destination
    if downloaded:
        MODEL_VOLUME.commit()
    return paths


def resolve_platofold_recipe_from_params(params: dict[str, Any]) -> PlatofoldRecipe:
    """Resolve the active recipe from request params and environment defaults."""
    from .platofold_fusion import DEFAULT_PLATOFOLD_RECIPE, resolve_recipe

    recipe_name = (
        params.get("recipe")
        or os.environ.get("PLATOFOLD_RECIPE")
        or DEFAULT_PLATOFOLD_RECIPE
    )
    return resolve_recipe(
        recipe_name,
        recipient=params.get("recipient"),
        donors=params.get("donors"),
        alignment_mode=params.get("alignment_mode"),
        model_dropout=params.get("model_dropout"),
        temperature=params.get("temperature"),
        tau_sigma=params.get("tau_sigma"),
        tau_global=params.get("tau_global"),
        recycle_cleanup=params.get("recycle_cleanup"),
        num_samples=params.get("num_samples"),
        num_steps=params.get("num_steps"),
    )


def _annotate_consensus_scores(
    output_dir: Path,
    recipe: PlatofoldRecipe,
    subset_by_sample: dict[int, str] | None = None,
) -> None:
    """Write ``foldism_consensus_score`` into every sample confidence summary."""
    if "/opt/foldism" not in sys.path:
        sys.path.insert(0, "/opt/foldism")
    from confidence import protein_structure
    from platofold_fusion import rank_samples_by_consensus

    summaries = sorted(
        output_dir.rglob("*_summary_confidence_sample_*.json"),
        key=lambda p: int(p.name.split("summary_confidence_sample_")[1].split(".")[0]),
    )
    if not summaries:
        raise RuntimeError("Platofold produced no confidence summary files")

    ca_list = []
    chain_ids = None
    self_confs: list[float] = []
    parsed: list[tuple[int, Path, dict[str, Any]]] = []
    for path in summaries:
        sample_idx = int(path.name.split("summary_confidence_sample_")[1].split(".")[0])
        summary = json.loads(path.read_text())
        cif = path.with_name(path.name.replace("_summary_confidence", "")).with_suffix(
            ".cif"
        )
        ca, chains, _sequences = protein_structure(cif)
        ca_list.append(ca)
        if chain_ids is None:
            chain_ids = chains
        self_confs.append(float(summary.get("ranking_score") or 0.0))
        parsed.append((sample_idx, path, summary))

    consensus_scores = rank_samples_by_consensus(
        ca_list,
        chain_ids=chain_ids,
        self_confidences=self_confs,
        consensus_weight=recipe.consensus_weight,
        confidence_weight=recipe.confidence_weight,
    )
    for (sample_idx, path, summary), cons_score in zip(
        parsed, consensus_scores, strict=True
    ):
        summary["foldism_consensus_score"] = cons_score
        summary["platofold_recipe"] = recipe.name
        summary["platofold_recipient"] = recipe.recipient
        summary["platofold_donors"] = list(recipe.donors)
        summary["platofold_alignment_mode"] = recipe.alignment_mode
        if subset_by_sample and sample_idx in subset_by_sample:
            summary["platofold_subset"] = subset_by_sample[sample_idx]
        path.write_text(json.dumps(summary))


def _stage_subset_dump(
    src_dir: Path, dst_dir: Path, sample_offset: int
) -> int:
    """Move dumped ``sample_k`` files from ``src_dir`` into ``dst_dir`` reindexed from ``sample_offset``.

    UUID-prefixed ``*_confidence_arrays.npz`` files keep their exact filenames so
    ``summary["confidence_arrays_file"]`` references remain intact.
    """
    import re

    sample_pat = re.compile(r"(_sample_)(\d+)")
    max_local = -1
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src_dir)
        if rel.name.endswith("_confidence_arrays.npz"):
            target = dst_dir / rel
        else:
            match = sample_pat.search(rel.name)
            if match is not None:
                local_idx = int(match.group(2))
                max_local = max(max_local, local_idx)
                new_name = sample_pat.sub(
                    rf"\g<1>{sample_offset + local_idx}", rel.name, count=1
                )
                target = dst_dir / rel.with_name(new_name)
            else:
                target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        path.replace(target)
    return sample_offset + max_local + 1 if max_local >= 0 else sample_offset


def _clone_data(obj: Any) -> Any:
    """Recursively copy featurized input dicts and clone tensors across calls."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _clone_data(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_data(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_data(v) for v in obj)
    return obj


def _run_recipient_decode(
    *,
    recipient: str,
    params: dict[str, Any],
    recipe: PlatofoldRecipe,
    job_id: str | None,
) -> list[tuple[Path, bytes]]:
    """Run donor trunks in parallel, fuse on GPU, and decode in ``recipient``."""
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    os.environ.setdefault("MMSEQS_SERVICE_HOST_URL", "DISABLED")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if "/opt/foldism" not in sys.path:
        sys.path.insert(0, "/opt/foldism")
    from confidence import (
        cache_supports,
        downloadable,
        finalize_native_outputs,
        install_native,
    )
    from platofold_fusion import (
        PLATOFOLD_MAP_SHA256,
        af3_trunk_decode_hook,
        load_alignment_file,
        maps_to_torch,
        prepare_recipient_subsets_torch,
        unpack_trunk_payload,
    )

    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()
    t0 = time.monotonic()

    input_str = params["input_str"]
    input_name = params.get("input_name", "input")
    seed = int(params.get("seed", 42))
    use_msa = bool(params.get("use_msa", True))
    pair_msa = bool(params.get("pair_msa", True))
    msa_result = params.get("msa_result") if use_msa else None
    active = bool(
        params.get("calculate_actifptm", True)
        or params.get("download_confidence_data", True)
    )
    download_arrays = bool(params.get("download_confidence_data", True))

    map_paths = (
        ensure_platofold_maps(recipe) if recipe.alignment_mode == "saved" else {}
    )

    # Spawn all non-recipient donor trunks in parallel before running our own trunk.
    remote_donors = [d for d in recipe.donors if d != recipient]
    handles: dict[str, Any] = {}
    for donor in remote_donors:
        write_log_line(
            job_id,
            "platofold_logs",
            f"[platofold] Spawning donor trunk: {donor}",
            "platofold",
        )
        handles[donor] = DONOR_TRUNK_FUNCTIONS[donor].spawn(
            input_str=input_str,
            input_name=input_name,
            seed=seed,
            use_msa=use_msa,
            pair_msa=pair_msa,
            msa_result=msa_result,
            job_id=job_id,
        )

    # Install Foldism native confidence hook before constructing InferenceRunner.
    if recipient == "mol1":
        install_native(importlib.import_module("mol.model.sample_confidence"), "mol1")
    else:
        _setup_protenix2_symlinks()
        install_native(
            importlib.import_module("protenix.model.sample_confidence"), "protenix2"
        )

    with TemporaryDirectory() as directory:
        root = Path(directory)
        input_path, output = root / "input.json", root / "out"
        output.mkdir(parents=True, exist_ok=True)
        os.environ["FOLDISM_ACTIFPTM"] = "1" if active else "0"
        os.environ["FOLDISM_CONFIDENCE_DIR"] = str(output) if download_arrays else ""

        if recipient == "mol1":
            from mol.data.inference.infer_dataloader import InferenceDataset
            from mol.runner.inference import InferenceRunner, update_inference_configs
            from mol.utils.seed import seed_everything

            input_path.write_text(
                _fasta_to_opendde_json(
                    input_str,
                    input_name,
                    seed,
                    msa_result,
                    root / "msas",
                    pair_msa=pair_msa,
                )
            )
            configs = build_mol1_configs(
                input_json_path=str(input_path),
                dump_dir=str(output),
                use_msa=use_msa,
                n_cycle=20,
                n_step=recipe.num_steps,
                n_sample=recipe.num_samples,
            )
            own_cycles = 20
        else:
            from protenix.data.inference.infer_dataloader import InferenceDataset
            from protenix.utils.seed import seed_everything
            from runner.inference import InferenceRunner, update_inference_configs

            input_path.write_text(
                _fasta_to_protenix2_json(
                    input_str,
                    input_name,
                    msa_result,
                    root / "msas",
                    pair_msa=pair_msa,
                )
            )
            configs = build_protenix2_configs(
                input_json_path=str(input_path),
                dump_dir=str(output),
                use_msa=use_msa,
                n_cycle=10,
                n_step=recipe.num_steps,
                n_sample=recipe.num_samples,
            )
            own_cycles = 10

        runner = InferenceRunner(configs)
        runner.dumper.sorted_by_ranking_score = False
        data, atom_array, err = InferenceDataset(configs=configs)[0]
        if err:
            raise RuntimeError(f"Platofold ({recipient}) featurization failed: {err}")
        n_token = int(data["N_token"].item())
        configs = update_inference_configs(configs, n_token)
        runner.update_model_configs(configs)

        donor_payloads: dict[str, dict[str, Any]] = {}
        if recipient in recipe.donors:
            write_log_line(
                job_id,
                "platofold_logs",
                f"[platofold] Running local {recipient} trunk (N_cycle={own_cycles}, L={n_token})",
                "platofold",
            )
            runner.model.N_cycle = own_cycles
            seed_everything(seed=seed, deterministic=True)
            torch.use_deterministic_algorithms(True, warn_only=True)
            donor_payloads[recipient] = extract_af3_trunk_from_runner(
                runner, _clone_data(data), recipient
            )

        for donor, handle in handles.items():
            raw_bytes = handle.get()
            donor_payloads[donor] = unpack_trunk_payload(raw_bytes)
            write_log_line(
                job_id,
                "platofold_logs",
                f"[platofold] Collected donor trunk: {donor}",
                "platofold",
            )

        import numpy as np

        device = torch.device("cuda")
        maps_torch: dict[str, dict[str, Any] | None] = {recipient: None}
        for donor, map_path in map_paths.items():
            parsed = load_alignment_file(
                map_path,
                donor,
                recipient,
                expected_sha256=PLATOFOLD_MAP_SHA256.get(
                    f"alignments/{donor}_to_{recipient}_ridge.npz"
                ),
            )
            maps_torch[donor] = maps_to_torch(parsed, donor, recipient, device)

        chain_seqs = extract_chain_sequences(input_str)
        chain_ids = np.array(
            [c_idx for c_idx, seq in enumerate(chain_seqs) for _ in seq],
            dtype=np.int32,
        )
        subset_states, diagnostics = prepare_recipient_subsets_torch(
            recipe=recipe,
            donor_payloads=donor_payloads,
            maps_by_donor=maps_torch,
            chain_ids=chain_ids if len(chain_ids) == n_token else None,
            device=device,
        )
        del donor_payloads, maps_torch
        torch.cuda.empty_cache()

        total_recycle_s = 0.0
        subset_by_sample: dict[int, str] = {}
        sample_offset = 0
        orig_dump_dir = runner.dumper.base_dir
        entity_poly_type = {
            k: v for k, v in data["entity_poly_type"].items() if v != "non-polymer"
        }

        for sub_idx, entry in enumerate(subset_states):
            sub_tag = entry["subset"]
            sub_rc = int(entry["recycle_cleanup"])
            write_log_line(
                job_id,
                "platofold_logs",
                f"[platofold] Decoding subset {sub_idx + 1}/{len(subset_states)} "
                f"({sub_tag}, rc={sub_rc}, samples={recipe.num_samples})",
                "platofold",
            )
            sub_out = root / f"sub_{sub_idx}" if len(subset_states) > 1 else output
            sub_out.mkdir(parents=True, exist_ok=True)
            os.environ["FOLDISM_CONFIDENCE_DIR"] = (
                str(sub_out) if download_arrays else ""
            )
            runner.dumper.base_dir = str(sub_out)
            runner.model.N_cycle = max(1, sub_rc)
            seed_everything(seed=seed + sub_idx, deterministic=True)
            torch.use_deterministic_algorithms(True, warn_only=True)
            with af3_trunk_decode_hook(
                runner.model,
                family=recipient,
                s_trunk=entry["s"],
                z_trunk=entry["z"],
                recycle_cleanup=sub_rc,
            ) as hook_info:
                prediction = runner.predict(_clone_data(data))
            total_recycle_s += float(hook_info.get("recycle_seconds", 0.0))

            runner.dumper.dump(
                dataset_name="",
                pdb_id=input_name,
                seed=seed,
                pred_dict=prediction,
                atom_array=atom_array,
                entity_poly_type=entity_poly_type,
            )
            if len(subset_states) > 1:
                next_offset = _stage_subset_dump(sub_out, output, sample_offset)
                for s_i in range(sample_offset, next_offset):
                    subset_by_sample[s_i] = sub_tag
                sample_offset = next_offset
            else:
                for s_i in range(recipe.num_samples):
                    subset_by_sample[s_i] = sub_tag
            entry["s"] = None
            entry["z"] = None
            del prediction
            torch.cuda.empty_cache()

        runner.dumper.base_dir = orig_dump_dir
        os.environ["FOLDISM_CONFIDENCE_DIR"] = str(output) if download_arrays else ""
        del subset_states
        torch.cuda.empty_cache()

        finalize_native_outputs(output, chain_seqs, active)
        _annotate_consensus_scores(output, recipe, subset_by_sample=subset_by_sample)

        diagnostics["recycle_seconds"] = round(total_recycle_s, 3)
        diagnostics["total_seconds"] = round(time.monotonic() - t0, 3)
        (output / "platofold_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2)
        )

        outputs = [
            (path.relative_to(output), path.read_bytes())
            for path in output.rglob("*")
            if path.is_file() and downloadable(path)
        ]
        if not outputs:
            raise RuntimeError("Platofold produced no downloadable output files")

        cache_key = platofold_cache_key(params)
        cache_path = PLATOFOLD_CACHE_ROOT / cache_key
        cache_path.mkdir(parents=True, exist_ok=True)
        for relative, payload in outputs:
            destination = cache_path / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
        if download_arrays and not cache_supports(cache_path, True, True):
            raise ValueError(
                "Requested confidence arrays are missing from Platofold outputs"
            )
        (cache_path / "_COMPLETE").touch()
        CACHE_VOLUME.commit()
        write_log_line(
            job_id,
            "platofold_logs",
            f"[platofold] Complete ({recipe.name}, {diagnostics['total_seconds']:.1f}s)",
            "platofold",
        )
        return outputs


# =============================================================================
# Modal Functions (Recipients + Lightweight CPU Router)
# =============================================================================

platofold_mol1_image = mol1_trunk_image
platofold_protenix2_image = protenix2_image
platofold_router_image = (
    Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "gemmi")
    .add_local_file(
        Path(__file__).with_name("confidence.py"),
        "/opt/foldism/confidence.py",
    )
    .add_local_file(
        Path(__file__).with_name("platofold_fusion.py"),
        "/opt/foldism/platofold_fusion.py",
    )
)


@app.function(
    image=platofold_mol1_image,
    gpu="L40S",
    cpu=6,
    memory=65_536,
    timeout=TIMEOUT * 60,
    scaledown_window=120,
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def platofold_decode_mol1(
    params: dict[str, Any], job_id: str | None = None
) -> list[tuple[Path, bytes]]:
    """Fuse aligned donor trunks and decode through Mol-1 (rc=1 MSA-free)."""
    recipe = resolve_platofold_recipe_from_params(params)
    return _run_recipient_decode(
        recipient="mol1", params=params, recipe=recipe, job_id=job_id
    )


@app.function(
    image=platofold_protenix2_image,
    gpu="L40S",
    cpu=6,
    memory=49_152,
    timeout=TIMEOUT * 60,
    scaledown_window=120,
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def platofold_decode_protenix2(
    params: dict[str, Any], job_id: str | None = None
) -> list[tuple[Path, bytes]]:
    """Fuse aligned donor trunks and decode through Protenix-v2 (rc=1 MSA-free)."""
    recipe = resolve_platofold_recipe_from_params(params)
    return _run_recipient_decode(
        recipient="protenix2", params=params, recipe=recipe, job_id=job_id
    )


@app.function(
    image=platofold_router_image,
    timeout=TIMEOUT * 60,
    volumes={"/cache": CACHE_VOLUME},
)
def platofold_predict(
    params: dict[str, Any], overwrite: bool = False, job_id: str | None = None
) -> list[tuple[Path, bytes]]:
    """Cache-aware CPU entrypoint for Platofold dispatching to the active recipient."""
    from .confidence import cache_supports, downloadable

    CACHE_VOLUME.reload()
    recipe = resolve_platofold_recipe_from_params(params)
    active = bool(
        params.get("calculate_actifptm", True)
        or params.get("download_confidence_data", True)
    )
    download_arrays = bool(params.get("download_confidence_data", True))

    cache_key = platofold_cache_key(params)
    cache_path = PLATOFOLD_CACHE_ROOT / cache_key
    marker = cache_path / "_COMPLETE"
    if (
        not overwrite
        and marker.exists()
        and cache_supports(cache_path, active, download_arrays)
    ):
        write_log_line(
            job_id,
            "platofold_logs",
            f"[platofold] Cache HIT: {cache_key} ({recipe.name})",
            "platofold",
        )
        return [
            (path.relative_to(cache_path), path.read_bytes())
            for path in cache_path.rglob("*")
            if path.is_file() and downloadable(path)
        ]

    chains = extract_chain_sequences(params["input_str"])
    records = list(fasta_iter(params["input_str"]))
    if len(chains) != len(records) or not chains:
        raise ValueError("Platofold accepts protein-only FASTA inputs")

    use_msa = bool(params.get("use_msa", True))
    if use_msa and not params.get("msa_result"):
        raise ValueError("Platofold requires shared MSAs when Use MSA is enabled")

    write_log_line(
        job_id,
        "platofold_logs",
        f"[platofold] Cache MISS: {cache_key} (recipe={recipe.name}, "
        f"donors={','.join(recipe.donors)}, recipient={recipe.recipient})",
        "platofold",
    )

    if recipe.recipient == "mol1":
        return platofold_decode_mol1.remote(params=params, job_id=job_id)
    if recipe.recipient == "protenix2":
        return platofold_decode_protenix2.remote(params=params, job_id=job_id)
    raise ValueError(f"Unsupported Platofold recipient: {recipe.recipient!r}")
