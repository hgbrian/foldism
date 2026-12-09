"""ESMFold2 (Biohub) structure prediction backend.

Single-sequence (or multi-chain complex) folding via the open-source
`esm` package at https://github.com/Biohub/esm — no API token required.
Model weights are pulled from HuggingFace (biohub/ESMFold2).
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from modal import Image

from .common import (
    CACHE_VOLUME,
    MODEL_VOLUME,
    TIMEOUT,
    app,
    esmfold2_cache_key,
    fasta_iter,
    write_esmfold2_paired_a3ms,
    write_log_line,
)

# =============================================================================
# Model Configuration
# =============================================================================

ESMFOLD2_HF_REPO = "biohub/ESMFold2"
# Pinned to the HF commit SHA we built/tested against. To upgrade: pick a new
# SHA from huggingface.co/biohub/ESMFold2/commits/main, bump this constant
# (which also bumps the cache key via esmfold2_cache_key), and rebuild.
ESMFOLD2_HF_REVISION = "1afea82e432079d9af2ebd71d1e4c339ecca2ff0"
ESMFOLD2_VOLUME_DIR = "/models/esmfold2"
# The esm library otherwise downloads ccd.pkl from the Hugging Face main branch at run time.
ESMFOLD2_CCD_PATH = f"{ESMFOLD2_VOLUME_DIR}/models--biohub--ESMFold2/snapshots/{ESMFOLD2_HF_REVISION}/ccd.pkl"
ESMFOLD2_GIT_REF = "90d6497a546bb55929c2d3ca2e313d4613ec1922"
TRANSFORMERS_VERSION = "5.16.0"
ESMFOLD2_RUNTIME = f"esm@{ESMFOLD2_GIT_REF}+transformers=={TRANSFORMERS_VERSION}+legacy-inference-v1"
ESMC_HF_REPO = "biohub/ESMC-6B"
ESMC_HF_REVISION = "45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a"

# =============================================================================
# Image
# =============================================================================


ESMFOLD2_MARKER = Path(ESMFOLD2_VOLUME_DIR) / "_DOWNLOADED"


def _download_esmfold2_models():
    """Pre-download ESMFold2 weights (including LFS shards) to the model volume."""
    from huggingface_hub import hf_hub_download, snapshot_download

    cache_dir = Path(ESMFOLD2_VOLUME_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        repo_id=ESMFOLD2_HF_REPO,
        filename="ccd.pkl",
        revision=ESMFOLD2_HF_REVISION,
        cache_dir=str(cache_dir),
    )
    MODEL_VOLUME.commit()

    if ESMFOLD2_MARKER.exists():
        print(f"[BUILD] ESMFold2 already on volume (marker present); skipping download")
        return

    print(f"[BUILD] Downloading {ESMFOLD2_HF_REPO}@{ESMFOLD2_HF_REVISION} to {cache_dir}...")
    snapshot_download(
        repo_id=ESMFOLD2_HF_REPO,
        revision=ESMFOLD2_HF_REVISION,
        cache_dir=str(cache_dir),
        allow_patterns=["*.safetensors", "*.bin", "*.json", "*.pkl", "*.txt", "*.model"],
    )
    ESMFOLD2_MARKER.touch()
    MODEL_VOLUME.commit()
    print(f"[BUILD] ESMFold2 weights downloaded ({sum(f.stat().st_size for f in cache_dir.rglob('*') if f.is_file()):,} bytes)")


def _download_pinned_esmc() -> None:
    """Cache the encoder revision validated with this ESMFold2 runtime."""
    from huggingface_hub import snapshot_download

    MODEL_VOLUME.reload()
    snapshot_download(
        repo_id=ESMC_HF_REPO,
        revision=ESMC_HF_REVISION,
        cache_dir=ESMFOLD2_VOLUME_DIR,
        allow_patterns=["*.safetensors", "*.json"],
    )
    MODEL_VOLUME.commit()


def _load_pinned_esmfold2():
    """Load the pinned fold and encoder checkpoints with `esm`'s own model class."""
    from esm.models.esmfold2 import EsmFold2Model

    volume = Path(ESMFOLD2_VOLUME_DIR)
    if not Path(ESMFOLD2_CCD_PATH).is_file():
        raise FileNotFoundError(f"Pinned CCD file missing: {ESMFOLD2_CCD_PATH}")
    model = EsmFold2Model.from_pretrained(
        str(volume / "models--biohub--ESMFold2" / "snapshots" / ESMFOLD2_HF_REVISION),
        load_esmc=False,
        device="cuda",
    )
    model.load_esmc(
        str(volume / "models--biohub--ESMC-6B" / "snapshots" / ESMC_HF_REVISION),
        precision="bf16",
    )
    # Match the first pin: no MSA depth cap. See LEGACY_FOLD_OPTIONS in confidence.py.
    model.config.msa_encoder.max_depth = None
    model.eval()
    print(f"[esmfold2] Verified fold {ESMFOLD2_HF_REVISION}; encoder {ESMC_HF_REVISION}")
    return model


esmfold2_image = (
    Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "wget")
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "HF_HOME": ESMFOLD2_VOLUME_DIR,
        "HF_HUB_CACHE": ESMFOLD2_VOLUME_DIR,
        "ESMCFOLD_CCD_PATH": ESMFOLD2_CCD_PATH,
    })
    .pip_install(
        f"transformers=={TRANSFORMERS_VERSION}",
        f"esm @ git+https://github.com/Biohub/esm.git@{ESMFOLD2_GIT_REF}",
    )
    .run_function(
        _download_esmfold2_models,
        volumes={"/models": MODEL_VOLUME},
        timeout=3600,
    )
)

esmfold2_image = (esmfold2_image
    .pip_install("gemmi", "numpy")
    .run_function(_download_pinned_esmc, volumes={"/models": MODEL_VOLUME}, timeout=1800)
    .add_local_file(Path(__file__).with_name("confidence.py"), "/opt/foldism/confidence.py")
)


# =============================================================================
# FASTA → ESMFold2 input
# =============================================================================


def _fasta_to_esmfold2_input(
    fasta_str: str,
    msa_result: dict | None = None,
    *,
    pair_msa: bool = True,
):
    """Build a StructurePredictionInput from a FASTA string.

    Header type tags (`protein|`, `dna|`, `rna|`, `ligand|`) are honored when
    present; otherwise sequences are treated as protein. Ligand sequences are
    interpreted as SMILES. If `msa_result` is provided, each protein chain is
    given its unpaired MSA (loaded from colabsearch's merged.a3m), plus paired
    rows tagged with `key=N` when `pair_msa=True` and `pair.a3m` is present.
    """
    from esm.models.esmfold2 import (
        DNAInput,
        LigandInput,
        ProteinInput,
        StructurePredictionInput,
    )

    try:
        from esm.models.esmfold2 import RNAInput
    except ImportError:
        RNAInput = None

    records = list(fasta_iter(fasta_str))
    protein_seqs: list[str] = []
    for seq_id, seq in records:
        first = seq_id.split("|")[0].lower() if "|" in seq_id else ""
        if first not in {"ligand", "dna", "rna"}:
            protein_seqs.append(seq)

    msa_by_prot_idx: dict[int, Any] = {}
    if msa_result and msa_result.get("unpaired"):
        from esm.utils.msa.msa import MSA

        unpaired_map = msa_result["unpaired"]
        paired_dir = msa_result.get("paired_dir") if pair_msa else None
        pair_path = (
            Path(paired_dir) / "pair.a3m"
            if paired_dir and len(protein_seqs) > 1
            else None
        )
        if pair_path is not None and pair_path.is_file():
            unpaired_paths = [
                (Path(unpaired_map[seq]) / "merged.a3m")
                if seq in unpaired_map
                else None
                for seq in protein_seqs
            ]
            with TemporaryDirectory() as tmp_dir:
                combined = write_esmfold2_paired_a3ms(
                    pair_path, unpaired_paths, protein_seqs, Path(tmp_dir)
                )
                for p_idx, a3m_path in combined.items():
                    msa_by_prot_idx[p_idx] = MSA.from_a3m(str(a3m_path))
            print(
                f"[esmfold2] Loaded paired+unpaired MSAs for {len(msa_by_prot_idx)} protein chain(s)"
            )
        else:
            loaded_by_seq: dict[str, Any] = {}
            for p_idx, seq in enumerate(protein_seqs):
                if seq not in loaded_by_seq and seq in unpaired_map:
                    merged = Path(unpaired_map[seq]) / "merged.a3m"
                    if merged.exists():
                        loaded_by_seq[seq] = MSA.from_a3m(str(merged))
                if seq in loaded_by_seq:
                    msa_by_prot_idx[p_idx] = loaded_by_seq[seq]
            print(
                f"[esmfold2] Loaded unpaired MSAs for {len(msa_by_prot_idx)} protein chain(s)"
            )

    chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    sequences: list = []
    prot_idx = 0
    for n, (seq_id, seq) in enumerate(records):
        first = seq_id.split("|")[0].lower() if "|" in seq_id else ""
        cid = chain_letters[n] if n < len(chain_letters) else f"chain_{n}"
        if first == "ligand":
            sequences.append(LigandInput(id=cid, smiles=seq))
        elif first == "dna":
            sequences.append(DNAInput(id=cid, sequence=seq))
        elif first == "rna":
            if RNAInput is None:
                raise ValueError("RNA inputs not supported by this esm version")
            sequences.append(RNAInput(id=cid, sequence=seq))
        else:
            sequences.append(
                ProteinInput(id=cid, sequence=seq, msa=msa_by_prot_idx.get(prot_idx))
            )
            prot_idx += 1

    return StructurePredictionInput(sequences=sequences)


# =============================================================================
# Prediction
# =============================================================================


@app.function(
    image=esmfold2_image,
    timeout=TIMEOUT * 60,
    gpu="A100-40GB",
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def esmfold2_predict(params: dict[str, Any], overwrite: bool = False, job_id: str | None = None) -> list:
    """Run ESMFold2 structure prediction."""
    import json
    import time
    import sys
    import tempfile
    import numpy as np
    sys.path.insert(0, "/opt/foldism")
    from confidence import calculate, esm_fold, protein_structure
    from .common import extract_chain_sequences

    input_str = params["input_str"]
    input_name = params.get("input_name", "input")
    seed = params.get("seed", 42)
    num_samples = params.get("num_diffusion_samples", 1)
    num_steps = params.get("num_sampling_steps", 50)  # Biohub README example value
    num_loops = params.get("num_loops", 3)
    use_msa = params.get("use_msa", True)
    msa_result = params.get("msa_result") if use_msa else None

    # Cache key includes use_msa, so True must mean "MSA actually attached".
    if use_msa and not msa_result:
        raise RuntimeError(
            "[esmfold2] use_msa=True but no msa_result provided. "
            "Pre-fetch via colabsearch or pass use_msa=False for PLM-only."
        )

    log_key = "esmfold2_logs"
    write_log_line(job_id, log_key, "[esmfold2] Starting...", "esmfold2")

    from .confidence import cache_supports

    cache_key = esmfold2_cache_key(params)
    cache_path = Path(f"/cache/esmfold2/{cache_key}")
    cache_marker = cache_path / "_COMPLETE"

    if not overwrite and cache_marker.exists() and cache_supports(cache_path, bool(params.get("calculate_actifptm", True) or params.get("download_confidence_data", True)), bool(params.get("download_confidence_data", True))):
        msg = f"[esmfold2] Cache HIT: {cache_key}"
        print(msg)
        write_log_line(job_id, log_key, msg, "esmfold2")
        CACHE_VOLUME.reload()
        return [(f.relative_to(cache_path), f.read_bytes()) for f in cache_path.glob("**/*") if f.is_file() and f.name != "_COMPLETE"]

    msg = f"[esmfold2] Cache MISS: {cache_key}"
    print(msg)
    write_log_line(job_id, log_key, msg, "esmfold2")

    from esm.models.esmfold2 import ESMFold2InputBuilder
    MODEL_VOLUME.reload()
    t0 = time.time()
    model = _load_pinned_esmfold2()
    msg = f"[esmfold2] Model loaded in {time.time() - t0:.1f}s"
    print(msg)
    write_log_line(job_id, log_key, msg, "esmfold2")

    pair_msa = bool(params.get("pair_msa", True))
    spi = _fasta_to_esmfold2_input(input_str, msa_result=msa_result, pair_msa=pair_msa)
    n_entities = len(spi.sequences)
    write_log_line(job_id, log_key, f"[esmfold2] {n_entities} entities, samples={num_samples}, steps={num_steps}, use_msa={use_msa and msa_result is not None}, pair_msa={pair_msa}", "esmfold2")

    t0 = time.time()
    results, captured = esm_fold(
        model, spi,
        calculate_actifptm=bool(params.get("calculate_actifptm", True) or params.get("download_confidence_data", True)),
        download_confidence_data=bool(params.get("download_confidence_data", True)),
        num_loops=num_loops,
        num_sampling_steps=num_steps,
        num_diffusion_samples=num_samples,
        seed=seed,
        complex_id=input_name,
    )
    msg = f"[esmfold2] fold() done in {time.time() - t0:.1f}s"
    print(msg)
    write_log_line(job_id, log_key, msg, "esmfold2")


    def _to_python(v):
        """Convert torch tensors / numpy arrays / scalars / containers to JSON-serializable Python."""
        if v is None:
            return None
        if hasattr(v, "tolist"):
            return v.tolist()
        if isinstance(v, dict):
            return {str(k): _to_python(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return [_to_python(x) for x in v]
        return v

    outputs: list[tuple[Path, bytes]] = []
    for idx, (sample, confidence) in enumerate(zip(results, captured, strict=True)):
        complex_obj = getattr(sample, "complex", sample)
        cif_str = complex_obj.to_mmcif()
        plddt = complex_obj.plddt
        plddt_list = plddt.tolist() if hasattr(plddt, "tolist") else list(plddt)
        mean_plddt = (sum(plddt_list) / len(plddt_list)) if plddt_list else 0.0
        # ESMFold 2's MolecularComplexResult also exposes ptm / iptm / pair_chains_iptm
        # at the result (not complex) level — pull them when present so the UI
        # can show interface confidence the same way it does for the AF3-style backends.
        scores = {
            "plddt": mean_plddt,
            "plddt_per_token": plddt_list,
            "num_tokens": len(plddt_list),
            "sample_index": idx,
            "ptm": _to_python(getattr(sample, "ptm", None)),
            "iptm": _to_python(getattr(sample, "iptm", None)),
            "chain_pair_iptm": _to_python(getattr(sample, "pair_chains_iptm", None)),
        }
        with tempfile.TemporaryDirectory() as directory:
            cif_path = Path(directory) / "structure.cif"
            cif_path.write_text(cif_str)
            ca, chains, sequences = protein_structure(cif_path)
        if sequences != extract_chain_sequences(input_str):
            raise ValueError("ESMFold2 structure sequences differ from ordered inputs")
        indices = np.flatnonzero(confidence["mask"])
        if len(indices) != len(ca):
            raise ValueError("ESMFold2 protein confidence requires protein-only inputs")
        native_ids = list(dict.fromkeys(confidence["chains"][indices].tolist()))
        observed_ids = confidence["chains"][indices].tolist()
        if observed_ids != sorted(observed_ids, key=native_ids.index):
            raise ValueError("ESMFold2 native chain tokens are interleaved")
        native_counts = [int((confidence["chains"][indices] == value).sum()) for value in native_ids]
        if native_counts != [len(sequence) for sequence in sequences]:
            raise ValueError("ESMFold2 confidence chain order differs from inputs")
        scores["interface_confidence"] = calculate(
            confidence["pae"][np.ix_(indices, indices)], ca, chains,
            scores["chain_pair_iptm"], confidence.get("active"),
            bool(params.get("calculate_actifptm", True) or params.get("download_confidence_data", True)), native_ids,
        )
        if params.get("download_confidence_data", True):
            import io
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **confidence["confidence_arrays"])
            outputs.append((Path(f"{input_name}_sample_{idx}_confidence_arrays.npz"), buffer.getvalue()))
        outputs.append((Path(f"{input_name}_sample_{idx}.cif"), cif_str.encode()))
        outputs.append((Path(f"{input_name}_sample_{idx}_scores.json"), json.dumps(scores).encode()))

    cache_path.mkdir(parents=True, exist_ok=True)
    for rel_path, content in outputs:
        out_path = cache_path / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(content)
    if params.get("download_confidence_data", True) and not cache_supports(cache_path, True, True):
        raise ValueError("Requested confidence arrays are missing from prediction outputs")
    cache_marker.touch()
    CACHE_VOLUME.commit()

    return outputs
