"""Shared native C++/CUDA runtime (`sokrypton/colabfold-cuda`) for all Foldism backends.

Provides one lightweight CUDA-only Modal image (zero PyTorch, zero JAX) containing
compiled `cf-af3`, `cf-ef2`, and `cf-af2` binaries (sm_80, sm_89, sm_90a), shared
weight caching/pre-unpacking on MODEL_VOLUME, paired/unpaired MSA formatting,
persistent `Af3Server`, and exact Foldism output/confidence adapters.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Self

from modal import Image

from .common import (
    MODEL_VOLUME,
    _shared_paired_rows,
    extract_chain_sequences,
    fasta_iter,
    write_log_line,
)

COLABFOLD_CUDA_REPO = "https://github.com/sokrypton/colabfold-cuda.git"
COLABFOLD_CUDA_COMMIT = "b455681c04e8e60bb23ac4f7c5e4502b1c8fbd0a"
COLABFOLD_CUDA_ROOT = "/opt/colabfold-cuda"
COLABFOLD_CUDA_WEIGHTS_DIR = "/models/colabfold-cuda"
COLABFOLD_CUDA_RUNTIME = f"colabfold-cuda@{COLABFOLD_CUDA_COMMIT[:10]}"

AF2_DISTOGRAM_HEADS_PATH = Path(COLABFOLD_CUDA_WEIGHTS_DIR) / "af2_multimer_distogram_heads.npz"
AF2_LEGACY_PARAMS_DIR = Path("/models/alphafold2/params")

PREFETCH_MODELS: tuple[str, ...] = (
    "protenix2",
    "mol1",
    "opendde",
    "opendde_v2",
    "ef2",
    "model_1_multimer_v3",
    "model_1_ptm",
)


def _extract_af2_multimer_distogram_heads() -> None:
    """Cache tiny (160 KB) DeepMind AF2 multimer distogram_head weights for native actifpTM."""
    import numpy as np

    if AF2_DISTOGRAM_HEADS_PATH.exists():
        return
    if not AF2_LEGACY_PARAMS_DIR.exists():
        return
    arrays: dict[str, Any] = {}
    for m in range(1, 6):
        npz_path = AF2_LEGACY_PARAMS_DIR / f"params_model_{m}_multimer_v3.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path) as data:
            w_key = "alphafold/alphafold_iteration/distogram_head/half_logits//weights"
            b_key = "alphafold/alphafold_iteration/distogram_head/half_logits//bias"
            if w_key in data and b_key in data:
                arrays[f"m{m}_w"] = np.asarray(data[w_key], dtype=np.float32)
                arrays[f"m{m}_b"] = np.asarray(data[b_key], dtype=np.float32)
    if arrays:
        AF2_DISTOGRAM_HEADS_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(AF2_DISTOGRAM_HEADS_PATH, **arrays)
        print(
            f"[colabfold-cuda] Cached AF2 multimer distogram heads ({len(arrays) // 2} models)"
        )


def _prefetch_colabfold_cuda_weights() -> None:
    """Download core colabfold-cuda weights into MODEL_VOLUME once during image build."""
    wdir = Path(COLABFOLD_CUDA_WEIGHTS_DIR)
    wdir.mkdir(parents=True, exist_ok=True)
    fetcher = f"{COLABFOLD_CUDA_ROOT}/cpp/featurise/fetch-weights"
    for model in PREFETCH_MODELS:
        print(f"[colabfold-cuda] Fetching weights for {model}...", flush=True)
        proc = subprocess.run(
            [fetcher, model, f"--weights-dir={COLABFOLD_CUDA_WEIGHTS_DIR}"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"fetch-weights failed for {model}:\n{proc.stdout[-2000:]}"
            )
    _extract_af2_multimer_distogram_heads()
    MODEL_VOLUME.commit()


colabfold_cuda_image = (
    Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install(
        "git",
        "curl",
        "gzip",
        "libzstd1",
        "ca-certificates",
        "build-essential",
    )
    .pip_install("numpy", "gemmi")
    .env({"PYTHONPATH": "/opt/foldism"})
    .add_local_file(
        Path(__file__).with_name("colabfold_cuda_patch.py"),
        "/opt/colabfold_cuda_patch.py",
        copy=True,
    )
    .run_commands(
        f"git clone --recursive {COLABFOLD_CUDA_REPO} {COLABFOLD_CUDA_ROOT}",
        f"cd {COLABFOLD_CUDA_ROOT} && git checkout {COLABFOLD_CUDA_COMMIT} && git submodule update --init --recursive",
        f"python3 /opt/colabfold_cuda_patch.py {COLABFOLD_CUDA_ROOT}",
        f"cd {COLABFOLD_CUDA_ROOT} && bash build.sh --archs='80 89 90' af3 af2 ef2",
        f"ls -lh {COLABFOLD_CUDA_ROOT}/cf-af3 {COLABFOLD_CUDA_ROOT}/cf-af2 {COLABFOLD_CUDA_ROOT}/cf-ef2",
    )
    .run_function(
        _prefetch_colabfold_cuda_weights,
        volumes={"/models": MODEL_VOLUME},
        timeout=1800,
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


# ---------------------------------------------------------------------------
# Weight Readiness & Subprocess Runner
# ---------------------------------------------------------------------------


def ensure_weights_present(model: str) -> None:
    """Fetch weights on demand if absent (e.g. AF2 models 2-5)."""
    wdir = Path(COLABFOLD_CUDA_WEIGHTS_DIR)
    wdir.mkdir(parents=True, exist_ok=True)
    fetcher = f"{COLABFOLD_CUDA_ROOT}/cpp/featurise/fetch-weights"
    proc = subprocess.run(
        [fetcher, model, f"--weights-dir={COLABFOLD_CUDA_WEIGHTS_DIR}"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"fetch-weights failed for {model}:\n{proc.stdout[-2000:]}")


def commit_unpacked_weights_if_changed(before_raw: set[str]) -> None:
    """Persist newly unpacked .raw weight dirs on MODEL_VOLUME for fast cold starts."""
    wdir = Path(COLABFOLD_CUDA_WEIGHTS_DIR)
    if not wdir.exists():
        return
    after_raw = {str(p) for p in wdir.rglob("*.raw")}
    if after_raw - before_raw:
        MODEL_VOLUME.commit()


def snapshot_raw_weight_dirs() -> set[str]:
    wdir = Path(COLABFOLD_CUDA_WEIGHTS_DIR)
    if not wdir.exists():
        return set()
    return {str(p) for p in wdir.rglob("*.raw")}


def run_binary(
    cmd: list[str],
    *,
    job_id: str | None = None,
    log_key: str = "backend_logs",
    method_name: str = "colabfold-cuda",
) -> tuple[float, str]:
    """Run a colabfold-cuda binary while streaming output to stdout and job_store."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        stripped = line.rstrip()
        if stripped:
            lines.append(stripped)
            write_log_line(job_id, log_key, stripped, method_name)
    rc = proc.wait()
    dt = time.perf_counter() - t0
    full_out = "\n".join(lines)
    if rc != 0:
        raise RuntimeError(
            f"[{method_name}] command failed (rc={rc}, {dt:.2f}s):\n"
            f"  {' '.join(cmd)}\n{full_out[-3000:]}"
        )
    return dt, full_out


class Af3Server:
    """Context manager for a persistent `cf-af3 --serve` process."""

    def __init__(
        self,
        model: str,
        serve_dir: Path,
        weights_dir: str = COLABFOLD_CUDA_WEIGHTS_DIR,
    ):
        self.model = model
        self.serve_dir = serve_dir
        self.weights_dir = weights_dir
        self.proc: subprocess.Popen[str] | None = None
        self.startup_s: float = 0.0

    def __enter__(self) -> Self:
        if self.serve_dir.exists():
            shutil.rmtree(self.serve_dir)
        self.serve_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.serve_dir / "server.log"
        self._log_file = log_path.open("w")
        cmd = [
            f"{COLABFOLD_CUDA_ROOT}/cf-af3",
            f"--serve={self.serve_dir}",
            f"--model={self.model}",
            f"--weights-dir={self.weights_dir}",
        ]
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.perf_counter() + 180.0
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                self._log_file.flush()
                err = log_path.read_text()[-3000:]
                raise RuntimeError(f"cf-af3 server ({self.model}) exited:\n{err}")
            if (self.serve_dir / "model").exists() and (
                self.serve_dir / "pid"
            ).exists():
                self.startup_s = time.perf_counter() - t0
                return self
            time.sleep(0.05)
        raise TimeoutError(f"cf-af3 server ({self.model}) failed to start in 180s")

    def run(
        self,
        args: list[str],
        *,
        job_id: str | None = None,
        log_key: str = "platofold_logs",
        method_name: str = "platofold",
    ) -> tuple[float, str]:
        cmd = [
            f"{COLABFOLD_CUDA_ROOT}/cf-af3",
            f"--server={self.serve_dir}",
            f"--weights-dir={self.weights_dir}",
            *args,
        ]
        return run_binary(cmd, job_id=job_id, log_key=log_key, method_name=method_name)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if hasattr(self, "_log_file"):
            self._log_file.close()


# ---------------------------------------------------------------------------
# MSA Preparation (Unpaired + Optional Paired)
# ---------------------------------------------------------------------------


def _restore_query_sequence(source: Path, destination: Path, sequence: str) -> None:
    """Copy a ColabSearch merged.a3m, ensuring row 0 is the exact query sequence."""
    lines = source.read_text().replace("\x00", "").splitlines()
    out: list[str] = []
    seen_header = 0
    replaced_first = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            seen_header += 1
            if seen_header == 1:
                out.append(">query")
                out.append(sequence)
                replaced_first = True
            else:
                out.append(line)
        elif seen_header >= 2:
            out.append(line)
    if not replaced_first:
        out = [">query", sequence]
    destination.write_text("\n".join(out) + "\n")


def prepare_cuda_msas(
    chain_sequences: list[str],
    msa_result: dict[str, Any] | None,
    msa_dir: Path,
    *,
    pair_msa: bool = True,
) -> tuple[str | None, str | None]:
    """Build comma-separated `--a3m=` and optional `--paired-a3m=` paths.

    Both `cf-af3` and `cf-af2` accept one unpaired A3M per chain and one
    row-aligned paired A3M per chain. Returns ``(a3m_arg, paired_a3m_arg)``.
    """
    if msa_result is None:
        return None, None

    msa_dir.mkdir(parents=True, exist_ok=True)
    unpaired_map = msa_result.get("unpaired", {})
    unpaired_paths: list[Path] = []
    for idx, seq in enumerate(chain_sequences):
        source_dir = unpaired_map.get(seq)
        if not source_dir:
            raise ValueError(f"Missing unpaired MSA for protein chain {idx}")
        src = Path(source_dir) / "merged.a3m"
        dest = msa_dir / f"chain_{idx}.a3m"
        _restore_query_sequence(src, dest, seq)
        unpaired_paths.append(dest)
    a3m_arg = ",".join(str(p) for p in unpaired_paths)

    paired_arg: str | None = None
    paired_dir = msa_result.get("paired_dir")
    if pair_msa and paired_dir and len(chain_sequences) > 1:
        shared = _shared_paired_rows(Path(paired_dir) / "pair.a3m", chain_sequences)
        if shared:
            # Collect sorted union of shared row indices so every chain gets
            # exact row-aligned files (gap-filled where a chain did not match).
            all_rows = sorted(
                {row_idx for rows in shared.values() for row_idx, _ in rows}
            )
            by_chain_row = {
                c_idx: dict(rows) for c_idx, rows in shared.items()
            }
            paired_paths: list[Path] = []
            for c_idx, seq in enumerate(chain_sequences):
                lines = [f">query_{c_idx}", seq]
                c_map = by_chain_row.get(c_idx, {})
                gap = "-" * len(seq)
                for row_idx in all_rows:
                    lines.append(f">pair_{row_idx}")
                    lines.append(c_map.get(row_idx, gap))
                pdest = msa_dir / f"chain_{c_idx}_paired.a3m"
                pdest.write_text("\n".join(lines) + "\n")
                paired_paths.append(pdest)
            paired_arg = ",".join(str(p) for p in paired_paths)

    return a3m_arg, paired_arg


def validate_protein_only_fasta(fasta_str: str, method_name: str) -> list[str]:
    """Extract ordered protein chain sequences and reject non-protein entries."""
    chain_sequences = extract_chain_sequences(fasta_str)
    records = list(fasta_iter(fasta_str))
    if len(chain_sequences) != len(records):
        raise ValueError(f"{method_name} accepts protein-only FASTA inputs")
    if not chain_sequences:
        raise ValueError(f"{method_name} input contains no protein chains")
    return chain_sequences


# ---------------------------------------------------------------------------
# Structure & Confidence Output Adapters (Exact Foldism Schemas)
# ---------------------------------------------------------------------------


def pdb_to_mmcif_text(pdb_path: Path) -> str:
    """Convert a PDB file to mmCIF text using gemmi."""
    import gemmi

    structure = gemmi.read_structure(str(pdb_path))
    structure.setup_entities()
    structure.assign_label_seq_id()
    return structure.make_mmcif_document().as_string()


def _pae_bin_centers(n_bins: int = 64) -> Any:
    """AF3 / Protenix / Mol-1 / OpenDDE / ESMFold2 / AF2 PAE bin centers (0..32 A)."""
    import numpy as np

    step = 32.0 / float(n_bins)
    return (np.arange(n_bins, dtype=np.float32) + 0.5) * step


def _chain_label_to_int(token_chain_ids: list[str]) -> tuple[Any, list[int]]:
    import numpy as np

    order = list(dict.fromkeys(token_chain_ids))
    mapping = {cid: idx for idx, cid in enumerate(order)}
    arr = np.asarray([mapping[cid] for cid in token_chain_ids], dtype=np.int64)
    return arr, list(range(len(order)))


def adapt_af3_sample(
    *,
    src_cif: Path,
    src_conf_json: Path,
    src_summary_json: Path,
    src_pae_logits_npy: Path | None,
    out_dir: Path,
    input_name: str,
    sample_idx: int,
    expected_sequences: list[str],
    calculate_actifptm: bool,
    download_confidence_data: bool,
) -> tuple[Path, Path, Path | None]:
    """Convert one cf-af3 sample into Foldism's native AF3-family output schema."""
    import numpy as np

    from .confidence import actifptm_pairs, calculate, protein_structure

    out_dir.mkdir(parents=True, exist_ok=True)
    dest_cif = out_dir / f"{input_name}_sample_{sample_idx}.cif"
    dest_summary = out_dir / f"{input_name}_summary_confidence_sample_{sample_idx}.json"
    dest_cif.write_bytes(src_cif.read_bytes())

    conf = json.loads(src_conf_json.read_text())
    summary = json.loads(src_summary_json.read_text())

    ca, chains, sequences = protein_structure(dest_cif)
    if sequences != expected_sequences:
        raise ValueError("Structure protein sequences differ from ordered inputs")

    pae = np.asarray(conf["pae"], dtype=np.float32)
    token_chain_ids = list(conf["token_chain_ids"])
    chain_ints, native_ids = _chain_label_to_int(token_chain_ids)

    active_scores: dict[str, float] | None = None
    arrays_path: Path | None = None
    if calculate_actifptm or download_confidence_data:
        if src_pae_logits_npy is None or not src_pae_logits_npy.exists():
            raise ValueError("Native PAE logits missing from cf-af3 output")
        if "contact_probs" not in conf:
            raise ValueError("Native contact_probs missing from cf-af3 output")
        pae_logits = np.load(src_pae_logits_npy).astype(np.float32, copy=False)
        contact_probs = np.asarray(conf["contact_probs"], dtype=np.float32)
        centers = _pae_bin_centers(int(pae_logits.shape[-1]))
        if calculate_actifptm and len(native_ids) > 1:
            active_scores = actifptm_pairs(pae_logits, centers, contact_probs, chain_ints)
        elif calculate_actifptm:
            active_scores = {}
        if download_confidence_data:
            arrays_name = f"{input_name}_sample_{sample_idx}_confidence_arrays.npz"
            arrays_path = out_dir / arrays_name
            np.savez(
                arrays_path,
                pae_logits=pae_logits,
                pae_bin_centers=centers,
                contact_probs=contact_probs,
                chain_ids=chain_ints,
            )
            summary["confidence_arrays_file"] = arrays_name

    native_iptm = summary.get("chain_pair_iptm")
    if native_iptm is not None:
        native_iptm = np.asarray(native_iptm, dtype=np.float64)[
            : len(sequences), : len(sequences)
        ]

    # Mirror Protenix/Mol-1/OpenDDE summary field names expected by foldism.py
    if "mean_plddt" in summary and "plddt" not in summary:
        summary["plddt"] = summary["mean_plddt"]
    # cf-af3 writes iptm=0.0 and ranking_score=0.2*ptm for single-chain monomers;
    # normalize monomer summaries to iptm=None and ranking_score=ptm (minus clash penalty).
    if len(sequences) == 1:
        summary["iptm"] = None
        if summary.get("ptm") is not None:
            has_clash = bool(summary.get("has_clash", False))
            summary["ranking_score"] = round(
                float(summary["ptm"]) - (100.0 if has_clash else 0.0), 4
            )
    summary["interface_confidence"] = calculate(
        pae,
        ca,
        chains,
        native_iptm,
        active_scores,
        calculate_actifptm,
        native_ids,
    )
    dest_summary.write_text(json.dumps(summary))
    return dest_cif, dest_summary, arrays_path


def adapt_af3_run_outputs(
    *,
    raw_out_cif: Path,
    num_samples: int,
    out_dir: Path,
    input_name: str,
    expected_sequences: list[str],
    calculate_actifptm: bool,
    download_confidence_data: bool,
) -> list[tuple[Path, bytes]]:
    """Collect all samples from a `cf-af3` invocation into Foldism output pairs."""
    from .confidence import downloadable

    stem = raw_out_cif.with_suffix("")
    for idx in range(num_samples):
        if num_samples == 1:
            s_cif = raw_out_cif
            s_base = stem
        else:
            s_base = Path(f"{stem}_sample{idx}")
            s_cif = Path(f"{s_base}.cif")
        adapt_af3_sample(
            src_cif=s_cif,
            src_conf_json=Path(f"{s_base}_confidences.json"),
            src_summary_json=Path(f"{s_base}_summary_confidences.json"),
            src_pae_logits_npy=Path(f"{s_base}_pae_logits.npy"),
            out_dir=out_dir,
            input_name=input_name,
            sample_idx=idx,
            expected_sequences=expected_sequences,
            calculate_actifptm=calculate_actifptm,
            download_confidence_data=download_confidence_data,
        )
    return [
        (path.relative_to(out_dir), path.read_bytes())
        for path in sorted(out_dir.rglob("*"))
        if path.is_file() and downloadable(path)
    ]


def adapt_ef2_sample(
    *,
    src_pdb: Path,
    src_conf_json: Path,
    src_summary_json: Path,
    src_pae_logits_npy: Path | None,
    out_dir: Path,
    input_name: str,
    sample_idx: int,
    expected_sequences: list[str],
    calculate_actifptm: bool,
    download_confidence_data: bool,
) -> list[tuple[Path, bytes]]:
    """Convert one cf-ef2 sample into Foldism's `esmfold2` output schema."""
    import numpy as np

    from .confidence import actifptm_pairs, calculate, protein_structure

    out_dir.mkdir(parents=True, exist_ok=True)
    cif_str = pdb_to_mmcif_text(src_pdb)
    dest_cif = out_dir / f"{input_name}_sample_{sample_idx}.cif"
    dest_cif.write_text(cif_str)

    conf = json.loads(src_conf_json.read_text())
    summary = json.loads(src_summary_json.read_text())

    ca, chains, sequences = protein_structure(dest_cif)
    if sequences != expected_sequences:
        raise ValueError("ESMFold2 structure sequences differ from ordered inputs")

    pae = np.asarray(conf["pae"], dtype=np.float32)
    token_chain_ids = list(conf["token_chain_ids"])
    chain_ints, native_ids = _chain_label_to_int(token_chain_ids)
    plddt_raw = [float(v) for v in conf.get("token_plddts", [])]
    # cf-ef2 emits 0-100; Foldism's esmfold2 scores.json uses 0-1 (normalized in foldism.py).
    # Decide scale once per sample so disordered residues <= 1.0 on 0-100 aren't inverted.
    mean_raw = float(
        summary.get(
            "mean_plddt", (sum(plddt_raw) / len(plddt_raw)) if plddt_raw else 0.0
        )
    )
    is_pct_scale = (bool(plddt_raw) and max(plddt_raw) > 1.0) or mean_raw > 1.0
    plddt_list = [v / 100.0 for v in plddt_raw] if is_pct_scale else plddt_raw
    mean_plddt = mean_raw / 100.0 if is_pct_scale else mean_raw

    active_scores: dict[str, float] | None = None
    outputs: list[tuple[Path, bytes]] = []
    scores: dict[str, Any] = {
        "plddt": mean_plddt,
        "plddt_per_token": plddt_list,
        "num_tokens": len(plddt_list),
        "sample_index": sample_idx,
        "ptm": summary.get("ptm"),
        "iptm": summary.get("iptm"),
        "chain_pair_iptm": summary.get("chain_pair_iptm"),
    }

    if calculate_actifptm or download_confidence_data:
        if src_pae_logits_npy is None or not src_pae_logits_npy.exists():
            raise ValueError("Native PAE logits missing from cf-ef2 output")
        if "contact_probs" not in conf:
            raise ValueError("Native contact_probs missing from cf-ef2 output")
        pae_logits = np.load(src_pae_logits_npy).astype(np.float32, copy=False)
        contact_probs = np.asarray(conf["contact_probs"], dtype=np.float32)
        centers = _pae_bin_centers(int(pae_logits.shape[-1]))
        if calculate_actifptm and len(native_ids) > 1:
            active_scores = actifptm_pairs(pae_logits, centers, contact_probs, chain_ints)
        elif calculate_actifptm:
            active_scores = {}
        if download_confidence_data:
            arrays_name = f"{input_name}_sample_{sample_idx}_confidence_arrays.npz"
            arrays_path = out_dir / arrays_name
            np.savez(
                arrays_path,
                pae_logits=pae_logits,
                pae_bin_centers=centers,
                contact_probs=contact_probs,
                chain_ids=chain_ints,
            )
            scores["confidence_arrays_file"] = arrays_name
            outputs.append((Path(arrays_name), arrays_path.read_bytes()))

    native_iptm = summary.get("chain_pair_iptm")
    if native_iptm is not None:
        native_iptm = np.asarray(native_iptm, dtype=np.float64)[
            : len(sequences), : len(sequences)
        ]
    scores["interface_confidence"] = calculate(
        pae,
        ca,
        chains,
        native_iptm,
        active_scores,
        calculate_actifptm,
        native_ids,
    )
    scores_path = out_dir / f"{input_name}_sample_{sample_idx}_scores.json"
    scores_bytes = json.dumps(scores).encode()
    scores_path.write_bytes(scores_bytes)
    outputs.append((Path(dest_cif.name), cif_str.encode()))
    outputs.append((Path(scores_path.name), scores_bytes))
    return outputs


def _af2_multimer_contacts_from_pair(pair_path: Path, model_num: int, n_res: int) -> Any | None:
    """Compute exact AF2 multimer P(Cb < 8 A) contacts from pair tensor + distogram head."""
    import numpy as np

    if not pair_path.exists():
        return None
    if not AF2_DISTOGRAM_HEADS_PATH.exists():
        _extract_af2_multimer_distogram_heads()
    if not AF2_DISTOGRAM_HEADS_PATH.exists():
        return None
    with np.load(AF2_DISTOGRAM_HEADS_PATH) as heads:
        wk, bk = f"m{model_num}_w", f"m{model_num}_b"
        if wk not in heads or bk not in heads:
            return None
        w = heads[wk].astype(np.float32)
        b = heads[bk].astype(np.float32)

    pair = np.fromfile(pair_path, dtype=np.float32)
    if pair.size != n_res * n_res * 128:
        return None
    pair = pair.reshape(n_res, n_res, 128)
    half = pair @ w + b
    logits = half + np.swapaxes(half, 0, 1)
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    # Bins 0..18 correspond to Cb distance < 8 A (2.3125 + 0.3125 * b)
    return probs[..., :19].sum(axis=-1).astype(np.float32)


def adapt_af2_outputs(
    *,
    model_runs: list[tuple[int, Path]],
    out_dir: Path,
    jobname: str,
    is_complex: bool,
    expected_sequences: list[str],
    calculate_actifptm: bool,
    download_confidence_data: bool,
) -> list[tuple[Path, bytes]]:
    """Rank and convert cf-af2 model runs into Foldism's AlphaFold2 output schema."""
    import numpy as np

    from .confidence import actifptm_pairs, calculate, protein_structure

    out_dir.mkdir(parents=True, exist_ok=True)
    family = "multimer_v3" if is_complex else "ptm"

    parsed: list[dict[str, Any]] = []
    for model_num, pdb_path in model_runs:
        stem = pdb_path.with_suffix("")
        conf = json.loads(Path(f"{stem}_confidences.json").read_text())
        summary = json.loads(Path(f"{stem}_summary_confidences.json").read_text())
        ptm = float(summary.get("ptm") or 0.0)
        iptm = summary.get("iptm")
        iptm_f = float(iptm) if iptm is not None else None
        rank_score = (
            (0.8 * iptm_f + 0.2 * ptm) if (is_complex and iptm_f is not None) else ptm
        )
        parsed.append(
            {
                "model_num": model_num,
                "pdb_path": pdb_path,
                "stem": stem,
                "conf": conf,
                "summary": summary,
                "ptm": ptm,
                "iptm": iptm_f,
                "rank_score": rank_score,
            }
        )

    parsed.sort(key=lambda r: r["rank_score"], reverse=True)
    outputs: list[tuple[Path, bytes]] = []

    for rank_idx, rec in enumerate(parsed, start=1):
        model_num = rec["model_num"]
        pdb_path = rec["pdb_path"]
        stem = rec["stem"]
        conf = rec["conf"]
        summary = rec["summary"]

        tag = f"rank_{rank_idx:03d}_alphafold2_{family}_model_{model_num}_seed_000"
        dest_pdb = out_dir / f"{jobname}_unrelaxed_{tag}.pdb"
        dest_pdb.write_bytes(pdb_path.read_bytes())

        ca, chains, sequences = protein_structure(dest_pdb)
        if sequences != expected_sequences:
            raise ValueError("AlphaFold2 structure sequences differ from ordered inputs")

        n_res = len(ca)
        pae = np.asarray(conf["pae"], dtype=np.float32)
        token_chain_ids = list(conf["token_chain_ids"])
        chain_ints, native_ids = _chain_label_to_int(token_chain_ids)

        pae_logits_path = Path(f"{stem}_pae_logits.f32")
        pair_path = Path(f"{stem}_pair.f32")
        contact_probs: Any | None = None
        if "contact_probs" in conf:
            contact_probs = np.asarray(conf["contact_probs"], dtype=np.float32)
        elif is_complex:
            contact_probs = _af2_multimer_contacts_from_pair(pair_path, model_num, n_res)

        active_scores: dict[str, float] | None = None
        arrays_name: str | None = None
        if calculate_actifptm or download_confidence_data:
            if not pae_logits_path.exists():
                raise ValueError("Native PAE logits missing from cf-af2 output")
            pae_logits = np.fromfile(pae_logits_path, dtype=np.float32).reshape(
                n_res, n_res, 64
            )
            centers = _pae_bin_centers(64)
            if calculate_actifptm and len(native_ids) > 1:
                if contact_probs is None:
                    raise ValueError(
                        "AF2 multimer distogram head weights missing; cannot compute native actifpTM"
                    )
                active_scores = actifptm_pairs(
                    pae_logits, centers, contact_probs, chain_ints
                )
            elif calculate_actifptm:
                active_scores = {}
            if download_confidence_data:
                arrays_name = f"{jobname}_scores_{tag}_confidence_arrays.npz"
                arrays_path = out_dir / arrays_name
                payload: dict[str, Any] = {
                    "pae_logits": pae_logits,
                    "pae_bin_centers": centers,
                    "chain_ids": chain_ints,
                }
                if contact_probs is not None:
                    payload["contact_probs"] = contact_probs
                np.savez(arrays_path, **payload)
                outputs.append((Path(arrays_name), arrays_path.read_bytes()))

        native_iptm = summary.get("chain_pair_iptm")
        if native_iptm is not None:
            native_iptm = np.asarray(native_iptm, dtype=np.float64)[
                : len(sequences), : len(sequences)
            ]

        # Build per-residue pLDDT array from PDB B-factors (CA atoms)
        import gemmi

        struct = gemmi.read_structure(str(dest_pdb))
        res_plddt = [
            float(res.find_atom("CA", "*").b_iso)
            for ch in struct[0]
            for res in ch
            if gemmi.find_tabulated_residue(res.name).is_amino_acid()
            and res.find_atom("CA", "*") is not None
        ]
        scores: dict[str, Any] = {
            "plddt": res_plddt,
            "max_pae": float(np.max(pae)) if pae.size else 0.0,
            "pae": pae.tolist(),
            "ptm": rec["ptm"],
            "iptm": rec["iptm"],
            "interface_confidence": calculate(
                pae,
                ca,
                chains,
                native_iptm,
                active_scores,
                calculate_actifptm,
                native_ids,
            ),
        }
        if arrays_name is not None:
            scores["confidence_arrays_file"] = arrays_name
        scores_name = f"{jobname}_scores_{tag}.json"
        scores_bytes = json.dumps(scores).encode()
        (out_dir / scores_name).write_bytes(scores_bytes)
        outputs.append((Path(dest_pdb.name), dest_pdb.read_bytes()))
        outputs.append((Path(scores_name), scores_bytes))

    return outputs


def run_af3_backend(
    *,
    method: str,
    cf_model: str,
    default_cycles: int,
    cache_key: str,
    params: dict[str, Any],
    overwrite: bool = False,
    job_id: str | None = None,
) -> list[tuple[Path, bytes]]:
    """Shared Modal worker execution for `cf-af3` backends (Protenix-v2, Mol-1, OpenDDE)."""
    from tempfile import TemporaryDirectory

    from .common import CACHE_VOLUME
    from .confidence import cache_supports, downloadable
    from .msa_transport import with_msa_fallback
    from .result_cache import cache_outputs, read_cached_outputs, reload_cache

    @with_msa_fallback
    def _run_with_msa(params: dict[str, Any]) -> list[tuple[Path, bytes]]:
        log_key = f"{method}_logs"
        MODEL_VOLUME.reload()
        reload_cache(CACHE_VOLUME.reload)

        active = bool(
            params.get("calculate_actifptm", True)
            or params.get("download_confidence_data", True)
        )
        download_arrays = bool(params.get("download_confidence_data", True))
        cache_path = Path(f"/cache/{method}") / cache_key
        validate = lambda d: cache_supports(d, active, download_arrays)  # noqa: E731
        if not overwrite:
            cached = read_cached_outputs(cache_path, validate=validate)
            if cached is not None:
                msg = f"[{method}] Cache HIT: {cache_key}"
                print(msg, flush=True)
                write_log_line(job_id, log_key, msg, method)
                return [(rel, data) for rel, data in cached if downloadable(rel)]

        use_msa = bool(params.get("use_msa", True))
        pair_msa = bool(params.get("pair_msa", True))
        msa_result = params.get("msa_result") if use_msa else None
        if use_msa and not msa_result:
            raise ValueError(f"{method} requires shared MSAs when Use MSA is enabled")

        input_str = params["input_str"]
        input_name = params.get("input_name", "input")
        seed = int(params.get("seed", 42))
        num_samples = int(params.get("num_samples", 1))
        num_steps = int(params.get("num_steps", 200))
        num_cycles = int(params.get("num_cycles", default_cycles))
        recycles = max(0, num_cycles - 1)

        chain_sequences = validate_protein_only_fasta(input_str, method)
        before_raw = snapshot_raw_weight_dirs()
        ensure_weights_present(cf_model)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            a3m_arg, paired_arg = prepare_cuda_msas(
                chain_sequences, msa_result, root / "msas", pair_msa=pair_msa
            )
            raw_cif = root / "raw" / f"{input_name}.cif"
            raw_cif.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                f"{COLABFOLD_CUDA_ROOT}/cf-af3",
                f"--model={cf_model}",
                f"--sequence={':'.join(chain_sequences)}",
                f"--recycles={recycles}",
                f"--steps={num_steps}",
                f"--samples={num_samples}",
                f"--seed={seed}",
                f"--weights-dir={COLABFOLD_CUDA_WEIGHTS_DIR}",
                f"--out={raw_cif}",
            ]
            if a3m_arg:
                cmd.append(f"--a3m={a3m_arg}")
            if paired_arg:
                cmd.append(f"--paired-a3m={paired_arg}")
            if active or download_arrays:
                cmd.append("--save-pae-logits")

            write_log_line(
                job_id,
                log_key,
                f"[{method}] Running cf-af3 --model={cf_model} "
                f"({len(chain_sequences)} chains, {sum(len(s) for s in chain_sequences)} aa, "
                f"passes={num_cycles}, steps={num_steps}, samples={num_samples}, "
                f"msa={'paired+unpaired' if paired_arg else ('unpaired' if a3m_arg else 'none')})",
                method,
            )
            dt, _out = run_binary(cmd, job_id=job_id, log_key=log_key, method_name=method)
            write_log_line(job_id, log_key, f"[{method}] cf-af3 done in {dt:.2f}s", method)
            commit_unpacked_weights_if_changed(before_raw)

            out_dir = root / "out"
            outputs = adapt_af3_run_outputs(
                raw_out_cif=raw_cif,
                num_samples=num_samples,
                out_dir=out_dir,
                input_name=input_name,
                expected_sequences=chain_sequences,
                calculate_actifptm=active,
                download_confidence_data=download_arrays,
            )

            if download_arrays and not cache_supports(out_dir, True, True):
                raise ValueError(
                    "Requested confidence arrays are missing from prediction outputs"
                )
            cache_outputs(
                cache_path,
                outputs,
                validate=validate,
                commit=CACHE_VOLUME.commit,
            )
            return outputs

    return _run_with_msa(params)

