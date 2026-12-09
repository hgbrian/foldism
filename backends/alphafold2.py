# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""AlphaFold 2 backend on Modal powered by native CUDA `colabfold-cuda` (`cf-af2`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .colabfold_cuda import (
    COLABFOLD_CUDA_ROOT,
    COLABFOLD_CUDA_RUNTIME,
    COLABFOLD_CUDA_WEIGHTS_DIR,
    adapt_af2_outputs,
    colabfold_cuda_image,
    commit_unpacked_weights_if_changed,
    ensure_weights_present,
    prepare_cuda_msas,
    run_binary,
    snapshot_raw_weight_dirs,
)
from .common import (
    CACHE_VOLUME,
    MODEL_VOLUME,
    TIMEOUT,
    alphafold_cache_key,
    app,
    extract_chain_sequences,
    fasta_iter,
    write_log_line,
)

COLABFOLD_GIT_REF = COLABFOLD_CUDA_RUNTIME


def _extract_af2_chain_sequences(params: dict[str, Any]) -> list[str]:
    """Extract ordered protein chain sequences from either original or colon-joined AF2 FASTA."""
    original_fasta = params.get("original_fasta")
    if original_fasta:
        chains = extract_chain_sequences(original_fasta)
        if chains:
            return chains
    input_str = params["input_str"]
    chains = extract_chain_sequences(input_str)
    if chains:
        return chains
    # Handle colon-joined AF2 format (>hash\nSEQ1:SEQ2)
    records = list(fasta_iter(input_str))
    if records:
        parts = [p.strip() for p in records[0][1].split(":") if p.strip()]
        if parts:
            return parts
    raise ValueError("AlphaFold2 input contains no protein chains")


@app.function(
    image=colabfold_cuda_image,
    timeout=TIMEOUT * 60,
    gpu="L40S",
    cpu=4,
    memory=32_768,
    scaledown_window=60,
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def alphafold_predict(
    params: dict[str, Any], overwrite: bool = False, job_id: str | None = None
) -> list:
    """Run AlphaFold2 structure prediction via native `cf-af2` on L40S."""
    from tempfile import TemporaryDirectory

    from .confidence import cache_supports

    log_key = "alphafold2_logs"
    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()

    input_name = params.get("input_name", "input.fasta")
    jobname = Path(input_name).stem
    models = [int(m) for m in params.get("models", [1])]
    num_recycles = int(params.get("num_recycles", 3))
    use_msa = bool(params.get("use_msa", True))
    pair_msa = bool(params.get("pair_msa", True))
    msa_result = params.get("msa_result") if use_msa else None

    if use_msa and not msa_result:
        raise RuntimeError(
            "[alphafold2] use_msa=True but no msa_result provided. "
            "Pre-fetch via colabsearch or pass use_msa=False for single_sequence mode."
        )

    active = bool(
        params.get("calculate_actifptm", True)
        or params.get("download_confidence_data", True)
    )
    download_arrays = bool(params.get("download_confidence_data", True))

    cache_key = alphafold_cache_key(params)
    cache_path = Path(f"/cache/alphafold2/{cache_key}")
    cache_marker = cache_path / "_COMPLETE"
    if (
        not overwrite
        and cache_marker.exists()
        and cache_supports(cache_path, active, download_arrays)
    ):
        msg = f"[alphafold2] Cache HIT: {cache_key}"
        print(msg, flush=True)
        write_log_line(job_id, log_key, msg, "alphafold2")
        return [
            (f.relative_to(cache_path), f.read_bytes())
            for f in sorted(cache_path.rglob("*"))
            if f.is_file() and f.name != "_COMPLETE"
        ]

    chain_sequences = _extract_af2_chain_sequences(params)
    is_complex = len(chain_sequences) > 1
    before_raw = snapshot_raw_weight_dirs()

    with TemporaryDirectory() as directory:
        root = Path(directory)
        a3m_arg, paired_arg = prepare_cuda_msas(
            chain_sequences, msa_result, root / "msas", pair_msa=pair_msa
        )
        raw_dir = root / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        out_dir = root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        seq_arg = ":".join(chain_sequences)
        model_runs: list[tuple[int, Path]] = []
        for m_num in models:
            cf_model = f"model_{m_num}_multimer_v3" if is_complex else f"model_{m_num}_ptm"
            ensure_weights_present(cf_model)
            raw_pdb = raw_dir / f"{jobname}_model_{m_num}.pdb"
            cmd = [
                f"{COLABFOLD_CUDA_ROOT}/cf-af2",
                f"--model={cf_model}",
                f"--sequence={seq_arg}",
                f"--recycles={num_recycles}",
                "--seed=0",
                f"--weights-dir={COLABFOLD_CUDA_WEIGHTS_DIR}",
                f"--out={raw_pdb}",
            ]
            if a3m_arg:
                cmd.append(f"--a3m={a3m_arg}")
            if paired_arg:
                cmd.append(f"--paired-a3m={paired_arg}")
            if active or download_arrays:
                cmd.append("--raw-confidences")

            write_log_line(
                job_id,
                log_key,
                f"[alphafold2] Running cf-af2 --model={cf_model} "
                f"({len(chain_sequences)} chains, {sum(len(s) for s in chain_sequences)} aa, "
                f"recycles={num_recycles}, "
                f"msa={'paired+unpaired' if paired_arg else ('unpaired' if a3m_arg else 'none')})",
                "alphafold2",
            )
            dt, _out = run_binary(
                cmd, job_id=job_id, log_key=log_key, method_name="alphafold2"
            )
            write_log_line(
                job_id,
                log_key,
                f"[alphafold2] {cf_model} done in {dt:.2f}s",
                "alphafold2",
            )
            model_runs.append((m_num, raw_pdb))

        commit_unpacked_weights_if_changed(before_raw)

        outputs = adapt_af2_outputs(
            model_runs=model_runs,
            out_dir=out_dir,
            jobname=jobname,
            is_complex=is_complex,
            expected_sequences=chain_sequences,
            calculate_actifptm=active,
            download_confidence_data=download_arrays,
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
