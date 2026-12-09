# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""ESMFold 2 backend on Modal powered by native CUDA `colabfold-cuda` (`cf-ef2`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .colabfold_cuda import (
    COLABFOLD_CUDA_ROOT,
    COLABFOLD_CUDA_RUNTIME,
    COLABFOLD_CUDA_WEIGHTS_DIR,
    adapt_ef2_sample,
    colabfold_cuda_image,
    commit_unpacked_weights_if_changed,
    ensure_weights_present,
    prepare_cuda_msas,
    run_binary,
    snapshot_raw_weight_dirs,
    validate_protein_only_fasta,
)
from .common import (
    CACHE_VOLUME,
    MODEL_VOLUME,
    TIMEOUT,
    app,
    esmfold2_cache_key,
    write_log_line,
)

ESMFOLD2_MODEL = "ef2"
ESMFOLD2_RUNTIME = COLABFOLD_CUDA_RUNTIME


@app.function(
    image=colabfold_cuda_image,
    timeout=TIMEOUT * 60,
    gpu="L40S",
    cpu=4,
    memory=32_768,
    scaledown_window=60,
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def esmfold2_predict(
    params: dict[str, Any], overwrite: bool = False, job_id: str | None = None
) -> list:
    """Run ESMFold2 structure prediction via native `cf-ef2` on L40S."""
    from tempfile import TemporaryDirectory

    from .confidence import cache_supports

    input_str = params["input_str"]
    input_name = params.get("input_name", "input")
    seed = int(params.get("seed", 42))
    num_samples = int(params.get("num_diffusion_samples", 1))
    num_steps = int(params.get("num_sampling_steps", 50))
    num_loops = int(params.get("num_loops", 3))
    use_msa = bool(params.get("use_msa", True))
    msa_result = params.get("msa_result") if use_msa else None

    if use_msa and not msa_result:
        raise RuntimeError(
            "[esmfold2] use_msa=True but no msa_result provided. "
            "Pre-fetch via colabsearch or pass use_msa=False for PLM-only."
        )

    log_key = "esmfold2_logs"
    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()

    active = bool(
        params.get("calculate_actifptm", True)
        or params.get("download_confidence_data", True)
    )
    download_arrays = bool(params.get("download_confidence_data", True))

    cache_key = esmfold2_cache_key(params)
    cache_path = Path(f"/cache/esmfold2/{cache_key}")
    cache_marker = cache_path / "_COMPLETE"
    if (
        not overwrite
        and cache_marker.exists()
        and cache_supports(cache_path, active, download_arrays)
    ):
        msg = f"[esmfold2] Cache HIT: {cache_key}"
        print(msg, flush=True)
        write_log_line(job_id, log_key, msg, "esmfold2")
        return [
            (f.relative_to(cache_path), f.read_bytes())
            for f in sorted(cache_path.rglob("*"))
            if f.is_file() and f.name != "_COMPLETE"
        ]

    chain_sequences = validate_protein_only_fasta(input_str, "ESMFold2")
    before_raw = snapshot_raw_weight_dirs()
    ensure_weights_present(ESMFOLD2_MODEL)

    with TemporaryDirectory() as directory:
        root = Path(directory)
        a3m_arg, _paired_arg = prepare_cuda_msas(
            chain_sequences, msa_result, root / "msas", pair_msa=False
        )
        raw_dir = root / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        out_dir = root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        seq_arg = ":".join(chain_sequences)
        passes = max(1, num_loops + 1)

        write_log_line(
            job_id,
            log_key,
            f"[esmfold2] Running cf-ef2 --model={ESMFOLD2_MODEL} "
            f"({len(chain_sequences)} chains, {sum(len(s) for s in chain_sequences)} aa, "
            f"passes={passes}, steps={num_steps}, samples={num_samples}, "
            f"use_msa={bool(a3m_arg)})",
            "esmfold2",
        )

        sample_pdbs: list[Path] = []
        if num_samples == 1:
            pdb_path = raw_dir / f"{input_name}_sample_0.pdb"
            cmd = [
                f"{COLABFOLD_CUDA_ROOT}/cf-ef2",
                f"--model={ESMFOLD2_MODEL}",
                f"--sequence={seq_arg}",
                f"--passes={passes}",
                f"--steps={num_steps}",
                f"--seed={seed}",
                f"--weights-dir={COLABFOLD_CUDA_WEIGHTS_DIR}",
                f"--out={pdb_path}",
            ]
            if a3m_arg:
                cmd.append(f"--a3m={a3m_arg}")
            if active or download_arrays:
                cmd.append("--save-pae-logits")
            dt, _out = run_binary(
                cmd, job_id=job_id, log_key=log_key, method_name="esmfold2"
            )
            write_log_line(
                job_id, log_key, f"[esmfold2] cf-ef2 done in {dt:.2f}s", "esmfold2"
            )
            sample_pdbs.append(pdb_path)
        else:
            batch_lines: list[str] = []
            for idx in range(num_samples):
                pdb_path = raw_dir / f"{input_name}_sample_{idx}.pdb"
                sample_pdbs.append(pdb_path)
                parts = [str(pdb_path), f"--sequence={seq_arg}", f"--seed={seed + idx}"]
                if a3m_arg:
                    parts.append(f"--a3m={a3m_arg}")
                batch_lines.append(" ".join(parts))
            batch_file = root / "ef2_batch.txt"
            batch_file.write_text("\n".join(batch_lines) + "\n")
            cmd = [
                f"{COLABFOLD_CUDA_ROOT}/cf-ef2",
                f"--model={ESMFOLD2_MODEL}",
                f"--batch={batch_file}",
                f"--passes={passes}",
                f"--steps={num_steps}",
                f"--weights-dir={COLABFOLD_CUDA_WEIGHTS_DIR}",
            ]
            if active or download_arrays:
                cmd.append("--save-pae-logits")
            dt, _out = run_binary(
                cmd, job_id=job_id, log_key=log_key, method_name="esmfold2"
            )
            write_log_line(
                job_id,
                log_key,
                f"[esmfold2] cf-ef2 batch ({num_samples} samples) done in {dt:.2f}s",
                "esmfold2",
            )

        commit_unpacked_weights_if_changed(before_raw)

        outputs: list[tuple[Path, bytes]] = []
        for idx, pdb_path in enumerate(sample_pdbs):
            stem = pdb_path.with_suffix("")
            outputs.extend(
                adapt_ef2_sample(
                    src_pdb=pdb_path,
                    src_conf_json=Path(f"{stem}_confidences.json"),
                    src_summary_json=Path(f"{stem}_summary_confidences.json"),
                    src_pae_logits_npy=Path(f"{stem}_pae_logits.npy"),
                    out_dir=out_dir,
                    input_name=input_name,
                    sample_idx=idx,
                    expected_sequences=chain_sequences,
                    calculate_actifptm=active,
                    download_confidence_data=download_arrays,
                )
            )

        cache_path.mkdir(parents=True, exist_ok=True)
        for rel_path, content in outputs:
            dest = cache_path / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        if download_arrays and not cache_supports(cache_path, True, True):
            raise ValueError(
                "Requested confidence arrays are missing from prediction outputs"
            )
        cache_marker.touch()
        CACHE_VOLUME.commit()
        return outputs
