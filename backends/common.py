"""Common utilities and shared resources for all backends."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from itertools import groupby
from pathlib import Path
from typing import Any

from modal import App, Dict, Image, Volume

# =============================================================================
# App and Configuration
# =============================================================================

app = App("foldism")
job_store = Dict.from_name("foldism-jobs", create_if_missing=True)

# GPU configuration - L40S default, configurable via environment
GPU = os.environ.get("GPU", "L40S")
TIMEOUT = int(os.environ.get("TIMEOUT", 60))  # 60 minutes default
CACHE_VERSION = "v2"  # v2: per-chain paired MSA, AF2 single_sequence mode, unified.json schema

# =============================================================================
# Real-time Log Streaming
# =============================================================================


def log_store_key(job_id: str, log_key: str) -> str:
    """Backend logs live under their own key so they never overwrite the orchestrator's job record."""
    return f"{job_id}:{log_key}"


def append_logs(job_id: str, log_key: str, lines: list[str]) -> None:
    key = log_store_key(job_id, log_key)
    job_store[key] = (job_store.get(key) or []) + lines
    job_store[key] = job_store[key][-1000:]  # Keep last 1000 lines


def write_log_line(job_id: str | None, log_key: str, line: str, method_name: str = "backend"):
    """Write a single log line to job_store if job_id provided."""
    if job_id:
        try:
            append_logs(job_id, log_key, [line])
        except Exception as e:
            print(f"[{method_name}] Failed to write log: {e}")


class LoggingOutput:
    """File-like object that writes to both stdout and job_store with batched writes."""

    def __init__(self, original_stdout, job_id: str | None, log_key: str):
        self.original_stdout = original_stdout
        self.job_id = job_id
        self.log_key = log_key
        self.buffer = ""
        self.log_buffer = []
        self.last_flush = __import__("time").time()
        self.FLUSH_INTERVAL = 10.0  # Flush every 10 seconds

    def _flush_logs(self):
        """Flush accumulated logs to job_store."""
        import time
        if self.log_buffer and self.job_id:
            try:
                append_logs(self.job_id, self.log_key, self.log_buffer)
            except Exception as e:
                self.original_stdout.write(f"[{self.log_key}] Failed to flush logs: {e}\n")
            self.log_buffer = []
        self.last_flush = time.time()

    def write(self, text):
        import re
        import time
        self.original_stdout.write(text)
        self.original_stdout.flush()

        # Buffer text and process line by line (handle both \n and \r for tqdm)
        self.buffer += text
        while re.search(r'[\n\r]', self.buffer):
            match = re.search(r'[\n\r]', self.buffer)
            line = self.buffer[:match.start()]
            self.buffer = self.buffer[match.end():]
            if line.strip():
                self.log_buffer.append(line.strip())

        # Flush logs periodically
        if time.time() - self.last_flush >= self.FLUSH_INTERVAL:
            self._flush_logs()

    def flush(self):
        self.original_stdout.flush()
        self._flush_logs()  # Also flush logs on explicit flush

# =============================================================================
# Volumes (2 total: models + cache)
# =============================================================================

MODEL_VOLUME = Volume.from_name("foldism-models", create_if_missing=True)
CACHE_VOLUME = Volume.from_name("foldism-cache", create_if_missing=True)

# =============================================================================
# Folding App Definitions
# =============================================================================


@dataclass
class FoldingApp:
    name: str
    key: str
    description: str
    input_format: str


FOLDING_APPS: dict[str, FoldingApp] = {
    "opendde": FoldingApp("OpenDDE", "opendde", "OpenDDE v1", "normalized_fasta"),
    "mol1": FoldingApp("Mol-1", "mol1", "Mol-1 base", "normalized_fasta"),
    "protenix2": FoldingApp("Protenix-v2", "protenix2", "Protenix-v2", "normalized_fasta"),
    "platofold": FoldingApp("Platofold", "platofold", "Platofold multi-trunk fusion + Model Dropout", "normalized_fasta"),
    "alphafold2": FoldingApp("AlphaFold2", "alphafold2", "AlphaFold2/ColabFold", "af2_fasta"),
    "esmfold2": FoldingApp("ESMFold 2", "esmfold2", "ESMFold 2 (Biohub, single-sequence)", "esmfold2_fasta"),
}

# =============================================================================
# FASTA Utilities
# =============================================================================

ALLOWED_AAS = set("ACDEFGHIKLMNPQRSTVWYX")


def fasta_iter(s: str):
    """Iterate over FASTA entries yielding (header, sequence) tuples."""
    with StringIO(s) as fh:
        faiter = (x[1] for x in groupby(fh, lambda line: line.startswith(">")))
        for header in faiter:
            header = next(header)[1:].strip()
            seq = "".join(s.strip() for s in next(faiter))
            yield header, seq


def extract_chain_sequences(fasta_str: str) -> list[str]:
    """Return the ordered list of protein chain sequences in the FASTA.

    Preserves order AND duplicates (so a homodimer of [X, X] returns [X, X],
    not [X]). Skips non-protein entries (dna|, rna|, ligand|, ion|) and any
    sequence that isn't valid amino acids.

    This is the single source of truth for "what chains am I folding?" inside
    every backend. Never iterate `msa_result["sequences"]` for that purpose —
    it is deduplicated and will collapse homomers.
    """
    chains: list[str] = []
    for seq_id, seq in fasta_iter(fasta_str):
        first_part = seq_id.split("|")[0].lower() if "|" in seq_id else ""
        if first_part in {"dna", "rna", "ligand", "ion"}:
            continue
        if all(aa.upper() in ALLOWED_AAS for aa in seq):
            chains.append(seq)
    return chains


# =============================================================================
# Paired MSA Formatting (Shared Across AF3-Family & ESMFold2 Backends)
# =============================================================================

_ESM_KEY_TOKEN_RE = re.compile(r"\s*key=-?\d+")


def parse_paired_a3m_entries(
    content: str, num_chains: int
) -> dict[int, list[tuple[str, str]]]:
    """Parse a ColabFold ``pair.a3m`` string into ``{chain_idx: [(header, seq), ...]}``."""
    entries: dict[int, list[tuple[str, str]]] = {i: [] for i in range(num_chains)}
    current_chain: int | None = None
    current_header: str | None = None
    seq_parts: list[str] = []

    def _flush() -> None:
        if current_chain is not None and current_header is not None and seq_parts:
            entries[current_chain].append((current_header, "".join(seq_parts)))

    for raw_line in content.replace("\x00", "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            _flush()
            seq_parts = []
            header = line[1:].strip()
            first_field = header.split("\t")[0].strip().split()[0]
            try:
                chain_num = int(first_field)
                if 101 <= chain_num < 101 + num_chains:
                    current_chain = chain_num - 101
            except ValueError:
                pass
            current_header = header
        else:
            if current_chain is not None and current_header is not None:
                seq_parts.append(line)
    _flush()
    return entries


def _valid_paired_row(seq: str, expected_len: int) -> bool:
    """Return True if ``seq`` matches ``expected_len`` aligned columns and is not all gaps."""
    aligned = [ch for ch in seq if not ch.islower() and ch != "."]
    if len(aligned) != expected_len:
        return False
    return any(ch != "-" for ch in aligned)


def _shared_paired_rows(
    pair_a3m_path: Path, chain_sequences: list[str]
) -> dict[int, list[tuple[int, str]]]:
    """Extract per-chain ``(row_idx, seq)`` pairs for rows shared by >= 2 chains."""
    if len(chain_sequences) < 2 or not pair_a3m_path.is_file():
        return {}
    entries = parse_paired_a3m_entries(pair_a3m_path.read_text(), len(chain_sequences))
    if not any(len(v) > 1 for v in entries.values()):
        return {}

    max_rows = max((len(v) for v in entries.values()), default=0)
    per_chain: dict[int, list[tuple[int, str]]] = {
        i: [] for i in range(len(chain_sequences))
    }
    for row_idx in range(1, max_rows):
        participants: list[tuple[int, str]] = []
        for c_idx, expected_seq in enumerate(chain_sequences):
            chain_rows = entries.get(c_idx, [])
            if row_idx < len(chain_rows):
                cand_seq = chain_rows[row_idx][1]
                if _valid_paired_row(cand_seq, len(expected_seq)):
                    participants.append((c_idx, cand_seq))
        if len(participants) >= 2:
            for c_idx, cand_seq in participants:
                per_chain[c_idx].append((row_idx, cand_seq))
    return {c_idx: rows for c_idx, rows in per_chain.items() if rows}


def write_paired_a3ms(
    pair_a3m_path: Path, chain_sequences: list[str], out_dir: Path
) -> dict[int, Path]:
    """Write per-chain ``pairedMsaPath`` A3Ms for Protenix-v2, Mol-1, and OpenDDE.

    Row ``k`` uses header ``>UniRef100_PAIR_P{k}`` so upstream ``MSAPairingEngine``
    (which extracts species IDs with ``^UniRef100_[^_]+_([^_/]+)``) aligns row ``k``
    across all participating chains.
    """
    shared = _shared_paired_rows(pair_a3m_path, chain_sequences)
    if not shared:
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[int, Path] = {}
    for c_idx, rows in shared.items():
        lines = [f">query_{c_idx}", chain_sequences[c_idx]]
        for row_idx, seq in rows:
            lines.append(f">UniRef100_PAIR_P{row_idx}")
            lines.append(seq)
        dest = out_dir / f"chain_{c_idx}_paired.a3m"
        dest.write_text("\n".join(lines) + "\n")
        paths[c_idx] = dest
    return paths


def write_esmfold2_paired_a3ms(
    pair_a3m_path: Path | None,
    unpaired_paths: list[Path | None],
    chain_sequences: list[str],
    out_dir: Path,
) -> dict[int, Path]:
    """Write per-chain A3Ms combining paired (``key={k}``) and unpaired rows for ESMFold2."""
    shared = (
        _shared_paired_rows(pair_a3m_path, chain_sequences)
        if pair_a3m_path is not None
        else {}
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[int, Path] = {}
    for c_idx, query_seq in enumerate(chain_sequences):
        paired_rows = shared.get(c_idx, [])
        unpaired_path = unpaired_paths[c_idx] if c_idx < len(unpaired_paths) else None
        if not paired_rows and (unpaired_path is None or not unpaired_path.is_file()):
            continue
        lines = [f">query_{c_idx}", query_seq]
        for row_idx, seq in paired_rows:
            lines.append(f">pair_{row_idx} key={row_idx}")
            lines.append(seq)
        if unpaired_path is not None and unpaired_path.is_file():
            raw_lines = unpaired_path.read_text().replace("\x00", "").splitlines()
            seen_headers = 0
            for raw in raw_lines:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(">"):
                    seen_headers += 1
                    if seen_headers == 1:
                        continue
                    cleaned_hdr = _ESM_KEY_TOKEN_RE.sub("", line).strip()
                    lines.append(cleaned_hdr or ">unpaired")
                elif seen_headers >= 2:
                    lines.append(line)
        dest = out_dir / f"esmfold2_chain_{c_idx}.a3m"
        dest.write_text("\n".join(lines) + "\n")
        paths[c_idx] = dest
    return paths


# =============================================================================
# Format Converters
# =============================================================================


def _fasta_to_af2_fasta(fasta_str: str) -> str:
    """Convert FASTA to AlphaFold2/ColabFold format.

    Output format: ><hash>
    SEQ1:SEQ2:SEQ3  (chains joined with colons on single line)
    """
    non_protein_types = {"dna", "rna", "ligand", "ion"}
    seqs = []
    for seq_id, seq in fasta_iter(fasta_str):
        first_part = seq_id.split("|")[0].lower() if "|" in seq_id else ""
        if first_part not in non_protein_types:
            seqs.append(seq)
    if not seqs:
        return fasta_str
    seq_hash = sha256(":".join(seqs).encode()).hexdigest()[:6]
    return f">{seq_hash}\n{':'.join(seqs)}"


def _normalize_fasta(fasta_str: str) -> str:
    """Normalize FASTA to use deterministic headers based on sequence hash."""
    seqs = [(seq_id, seq) for seq_id, seq in fasta_iter(fasta_str)]
    seq_hash = sha256(":".join(seq for _, seq in seqs).encode()).hexdigest()[:6]
    lines = []
    for i, (_, seq) in enumerate(seqs):
        lines.append(f">{seq_hash}_{i}")
        lines.append(seq)
    return "\n".join(lines)


CONVERTERS = {
    "normalized_fasta": _normalize_fasta,
    "af2_fasta": _fasta_to_af2_fasta,
    "esmfold2_fasta": _normalize_fasta,
}


def convert_for_app(fasta_str: str, app_key: str) -> str:
    app_def = FOLDING_APPS[app_key]
    return CONVERTERS[app_def.input_format](fasta_str)


# =============================================================================
# Cache Key Functions
# =============================================================================

def alphafold_cache_key(params: dict[str, Any]) -> str:
    """Generate cache key for AlphaFold2 predictions."""
    from .alphafold2 import COLABFOLD_GIT_REF
    input_hash = sha256(params.get("input_str", "").encode()).hexdigest()
    # `use_msa=True` means a pre-fetched colabsearch MSA is supplied;
    # `use_msa=False` lets colabfold use single_sequence mode.
    # These produce different outputs and must cache separately.
    cache_params = {
        "version": CACHE_VERSION,
        "scores_version": "protein-pairs-v1-ipsae-20260103",
        "calculate_actifptm": bool(params.get("calculate_actifptm", True)),
        "input_hash": input_hash,
        "models": params.get("models", [1]),
        "num_recycles": params.get("num_recycles", 3),
        "use_msa": params.get("use_msa", True),
        "colabfold_rev": COLABFOLD_GIT_REF,
    }
    if params.get("use_msa", True) and not params.get("pair_msa", True):
        cache_params["pair_msa"] = False
    if params.get("download_confidence_data", True):
        cache_params["download_confidence_data"] = True
    return sha256(json.dumps(cache_params, sort_keys=True).encode()).hexdigest()[:16]


def esmfold2_cache_key(params: dict[str, Any]) -> str:
    """Generate cache key for ESMFold2 predictions."""
    from .esmfold2 import (
        ESMC_HF_REPO,
        ESMC_HF_REVISION,
        ESMFOLD2_HF_REPO,
        ESMFOLD2_HF_REVISION,
        ESMFOLD2_RUNTIME,
    )
    input_hash = sha256(params.get("input_str", "").encode()).hexdigest()
    cache_params = {
        "version": CACHE_VERSION,
        "scores_version": "protein-pairs-v1-ipsae-20260103",
        "calculate_actifptm": bool(params.get("calculate_actifptm", True)),
        "input_hash": input_hash,
        "seed": params.get("seed", 42),
        "num_diffusion_samples": params.get("num_diffusion_samples", 1),
        "num_sampling_steps": params.get("num_sampling_steps", 50),
        "num_loops": params.get("num_loops", 3),
        "use_msa": params.get("use_msa", True),
        "model": "esmfold2",
        "runtime": ESMFOLD2_RUNTIME,
        "checkpoint": f"{ESMFOLD2_HF_REPO}@{ESMFOLD2_HF_REVISION}",
        "encoder_checkpoint": f"{ESMC_HF_REPO}@{ESMC_HF_REVISION}",
        # Bumped when scores.json schema grows (added ptm/iptm/chain_pair_iptm).
        # Old cached entries had only plddt fields and would mask the new metrics.
        "scores_v": "v2",
    }
    if params.get("use_msa", True) and params.get("pair_msa", True):
        cache_params["pair_msa"] = True
    if params.get("download_confidence_data", True):
        cache_params["download_confidence_data"] = True
    return sha256(json.dumps(cache_params, sort_keys=True).encode()).hexdigest()[:16]



def native_confidence_cache_key(model: str, revision: str, params: dict) -> str:
    """Separate model, inference settings, and confidence capabilities."""
    values = {"model": model, "revision": revision, "scores_version": "protein-pairs-v1-ipsae-20260103",
              "input": params.get("input_str", ""), "seed": params.get("seed", 42),
              "num_samples": params.get("num_samples", 1), "num_steps": params.get("num_steps", 200),
              "num_cycles": params.get("num_cycles", 20 if model == "mol1" else 10),
              "use_msa": params.get("use_msa", True),
              "calculate_actifptm": bool(params.get("calculate_actifptm", True))}
    if params.get("use_msa", True) and params.get("pair_msa", True):
        values["pair_msa"] = True
    if params.get("download_confidence_data", True):
        values["download_confidence_data"] = True
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def opendde_cache_key(params: dict) -> str:
    return native_confidence_cache_key("opendde", "eddd563ce96571f784012edd8f045181c8f8627d", params)


def mol1_cache_key(params: dict) -> str:
    return native_confidence_cache_key("mol1", "e6e64866ee89640a91cef7ee777a85f1d8be03bb", params)


def protenix2_cache_key(params: dict) -> str:
    from .protenix2 import PROTENIX2_MODEL_NAME, PROTENIX2_PACKAGE_VERSION

    return native_confidence_cache_key(
        "protenix2", f"{PROTENIX2_MODEL_NAME}@{PROTENIX2_PACKAGE_VERSION}", params
    )


def platofold_cache_key(params: dict[str, Any]) -> str:
    """Generate cache key for Platofold predictions including recipe, maps, and donor pins."""
    from .esmfold2 import ESMC_HF_REVISION, ESMFOLD2_HF_REVISION, ESMFOLD2_RUNTIME
    from .mol1 import MOL1_CHECKPOINT_SHA256, MOL1_REVISION
    from .platofold import PLATOFOLD_MAPS_REVISION, resolve_platofold_recipe_from_params
    from .platofold_trunks import OPENDDE2_CHECKPOINT_SHA256, OPENDDE2_REVISION
    from .protenix2 import PROTENIX2_MODEL_NAME, PROTENIX2_PACKAGE_VERSION

    recipe = resolve_platofold_recipe_from_params(params)
    donor_pins = {
        "esmfold2": f"{ESMFOLD2_HF_REVISION}:{ESMC_HF_REVISION}:{ESMFOLD2_RUNTIME}",
        "mol1": f"{MOL1_REVISION}:{MOL1_CHECKPOINT_SHA256[:12]}",
        "opendde2": f"{OPENDDE2_REVISION}:{OPENDDE2_CHECKPOINT_SHA256[:12]}",
        "protenix2": f"{PROTENIX2_MODEL_NAME}@{PROTENIX2_PACKAGE_VERSION}",
    }
    values: dict[str, Any] = {
        "model": "platofold",
        "version": CACHE_VERSION,
        "scores_version": "protein-pairs-v1-ipsae-20260103",
        "recipe": recipe.name,
        "donors": list(recipe.donors),
        "recipient": recipe.recipient,
        "alignment_mode": recipe.alignment_mode,
        "model_dropout": recipe.model_dropout,
        "temperature": recipe.temperature,
        "tau_sigma": recipe.tau_sigma,
        "tau_global": recipe.tau_global,
        "recycle_cleanup": recipe.recycle_cleanup,
        "selection": recipe.selection,
        "maps_revision": (
            PLATOFOLD_MAPS_REVISION if recipe.alignment_mode == "saved" else "selfkey-v1"
        ),
        "donor_pins": {d: donor_pins[d] for d in recipe.donors},
        "recipient_pin": donor_pins[recipe.recipient],
        "input": params.get("input_str", ""),
        "seed": int(params.get("seed", 42)),
        "num_samples": recipe.num_samples,
        "num_steps": recipe.num_steps,
        "use_msa": bool(params.get("use_msa", True)),
        "calculate_actifptm": bool(params.get("calculate_actifptm", True)),
    }
    if params.get("use_msa", True) and params.get("pair_msa", True):
        values["pair_msa"] = True
    if params.get("download_confidence_data", True):
        values["download_confidence_data"] = True
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def get_cache_key(method: str, params: dict[str, Any]) -> str:
    """Get cache key for any method."""
    if method == "opendde":
        return opendde_cache_key(params)
    if method == "mol1":
        return mol1_cache_key(params)
    if method == "protenix2":
        return protenix2_cache_key(params)
    if method == "platofold":
        return platofold_cache_key(params)
    if method == "alphafold2":
        return alphafold_cache_key(params)
    elif method == "esmfold2":
        return esmfold2_cache_key(params)
    else:
        raise ValueError(f"Unknown method: {method}")


def get_cache_subdir(method: str) -> str:
    """Get cache subdirectory for a method."""
    if method in {"opendde", "mol1", "protenix2", "platofold"}:
        return method
    if method == "alphafold2":
        return "alphafold2"
    elif method == "esmfold2":
        return "esmfold2"
    else:
        raise ValueError(f"Unknown method: {method}")


# =============================================================================
# Lightweight Cache Checker
# =============================================================================

cache_checker_image = Image.debian_slim(python_version="3.12")


@app.function(image=cache_checker_image, volumes={"/cache": CACHE_VOLUME}, timeout=60)
def check_cache(method: str, params: dict[str, Any]) -> list | None:
    """Check if cached result exists and return it, or None if cache miss.

    This is a lightweight CPU-only function that avoids spinning up GPU containers
    just to check if a result is already cached.
    """
    from pathlib import Path

    cache_key = get_cache_key(method, params)
    cache_subdir = get_cache_subdir(method)
    cache_path = Path(f"/cache/{cache_subdir}/{cache_key}")
    cache_marker = cache_path / "_COMPLETE"

    if not cache_marker.exists():
        print(f"[cache-check] {method} MISS: {cache_key}")
        return None

    print(f"[cache-check] {method} HIT: {cache_key}")
    CACHE_VOLUME.reload()

    return [
        (str(f.relative_to(cache_path)), f.read_bytes())
        for f in cache_path.glob("**/*")
        if f.is_file() and f.name != "_COMPLETE"
    ]
