# /// script
# requires-python = ">=3.12"
# dependencies = ["modal"]
# ///
"""Platofold multi-trunk representation fusion + Model Dropout on Modal (`colabfold-cuda`).

Runs donor Pairformer trunks (Mol-1, Protenix-v2, OpenDDE-v2) in native CUDA via
`cf-af3 --trunk-only`, aligns donor tensors on the fly into the recipient space
(zero saved alignment weights), fuses each non-empty donor subset with physical
distance spread + interface sharpness gating, and decodes all 7 subsets through
one warm `cf-af3 --serve` recipient with `rc = 1` MSA-free cleanup recycles.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .colabfold_cuda import (
    COLABFOLD_CUDA_RUNTIME,
    Af3Server,
    adapt_af3_sample,
    colabfold_cuda_image,
    commit_unpacked_weights_if_changed,
    ensure_weights_present,
    prepare_cuda_msas,
    snapshot_raw_weight_dirs,
    validate_protein_only_fasta,
)
from .common import (
    CACHE_VOLUME,
    MODEL_VOLUME,
    TIMEOUT,
    app,
    platofold_cache_key,
    write_log_line,
)
from .platofold_trunks import CF_AF3_DONOR_MODELS, extract_donor_trunk_local

PLATOFOLD_MAPS_REVISION = f"selfkey-{COLABFOLD_CUDA_RUNTIME}"


def resolve_platofold_recipe_from_params(params: dict[str, Any]) -> Any:
    """Resolve the active Platofold recipe from request params and defaults."""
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


def _fit_selfkey_intra_np(
    z_src: Any,
    z_dst: Any,
    s_src: Any,
    s_dst: Any,
    chain_ids: Any,
    *,
    rel_ridge_z: float = 1e-2,
    rel_ridge_s: float = 5e-2,
) -> tuple[Any, Any, float]:
    """Closed-form ridge Plato's Key fit on intra-chain pairs of the current target."""
    import numpy as np

    zx = np.asarray(z_src, dtype=np.float32)
    zy = np.asarray(z_dst, dtype=np.float32)
    d_x = int(zx.shape[-1])
    cids = np.asarray(chain_ids)
    fit_mask = cids[:, None] == cids[None, :]
    xf = zx[fit_mask]
    yf = zy[fit_mask]
    mu_x = xf.mean(axis=0)
    mu_y = yf.mean(axis=0)
    xfc = xf - mu_x
    yfc = yf - mu_y

    xtx = xfc.T @ xfc
    reg_z = np.float32(rel_ridge_z) * max(float(np.mean(np.diag(xtx))), 1e-6)
    xtx[np.diag_indices(d_x)] += reg_z
    w_z = np.linalg.solve(xtx, xfc.T @ yfc)

    z_pred_c = (zx - mu_x) @ w_z
    var_y = float(np.mean(np.square(yfc)))
    var_p = float(np.mean(np.square(z_pred_c[fit_mask])))
    scale_z = float(np.clip(np.sqrt(var_y / max(var_p, 1e-6)), 0.5, 1.5))
    z_aligned = (mu_y + scale_z * z_pred_c).astype(np.float32)

    cos_num = float(np.sum(yfc * (scale_z * z_pred_c[fit_mask])))
    cos_den = float(
        np.linalg.norm(yfc) * np.linalg.norm(scale_z * z_pred_c[fit_mask]) + 1e-8
    )
    pair_cos = cos_num / cos_den

    sx = np.asarray(s_src, dtype=np.float32)
    sy = np.asarray(s_dst, dtype=np.float32)
    ds_x = int(sx.shape[-1])
    mu_sx = sx.mean(axis=0)
    mu_sy = sy.mean(axis=0)
    sxc = sx - mu_sx
    syc = sy - mu_sy
    sxtx = sxc.T @ sxc
    reg_s = np.float32(rel_ridge_s) * max(float(np.mean(np.diag(sxtx))), 1e-6)
    sxtx[np.diag_indices(ds_x)] += reg_s
    w_s = np.linalg.solve(sxtx, sxc.T @ syc)
    s_pred_c = sxc @ w_s
    svar_y = float(np.mean(np.square(syc)))
    svar_p = float(np.mean(np.square(s_pred_c)))
    scale_s = float(np.clip(np.sqrt(svar_y / max(svar_p, 1e-6)), 0.5, 1.5))
    s_aligned = (mu_sy + scale_s * s_pred_c).astype(np.float32)
    return z_aligned, s_aligned, pair_cos


def _annotate_consensus_scores(
    output_dir: Path,
    recipe: Any,
    subset_by_sample: dict[int, str],
) -> None:
    """Write `foldism_consensus_score` into every sample confidence summary."""
    from .confidence import protein_structure
    from .platofold_fusion import rank_samples_by_consensus

    summaries = sorted(
        output_dir.rglob("*_summary_confidence_sample_*.json"),
        key=lambda p: int(p.name.split("summary_confidence_sample_")[1].split(".")[0]),
    )
    if not summaries:
        raise RuntimeError("Platofold produced no confidence summary files")

    ca_list = []
    chain_ids = None
    conf_scores: list[float] = []
    loaded: list[tuple[Path, int, dict[str, Any]]] = []
    for path in summaries:
        sample_idx = int(
            path.name.split("summary_confidence_sample_")[1].split(".")[0]
        )
        cif_path = path.with_name(
            path.name.replace("_summary_confidence", "")
        ).with_suffix(".cif")
        ca, chains, _seqs = protein_structure(cif_path)
        ca_list.append(ca)
        if chain_ids is None:
            chain_ids = chains
        summary = json.loads(path.read_text())
        conf_scores.append(float(summary.get("ranking_score") or 0.0))
        loaded.append((path, sample_idx, summary))

    cons_scores = rank_samples_by_consensus(
        ca_list,
        chain_ids=chain_ids,
        self_confidences=conf_scores,
        consensus_weight=0.5,
        confidence_weight=0.5,
    )
    for (path, sample_idx, summary), score in zip(loaded, cons_scores, strict=True):
        summary["foldism_consensus_score"] = round(float(score), 6)
        summary["platofold_recipe"] = recipe.name
        summary["platofold_subset"] = subset_by_sample.get(sample_idx, "full")
        path.write_text(json.dumps(summary))


@app.function(
    image=colabfold_cuda_image,
    gpu="H100",
    cpu=6,
    memory=49_152,
    timeout=TIMEOUT * 60,
    scaledown_window=60,
    volumes={"/models": MODEL_VOLUME, "/cache": CACHE_VOLUME},
)
def platofold_predict(
    params: dict[str, Any], overwrite: bool = False, job_id: str | None = None
) -> list:
    """Run Platofold multi-trunk fusion + Model Dropout via native CUDA `cf-af3` on H100."""
    from tempfile import TemporaryDirectory

    import numpy as np

    from .confidence import cache_supports, downloadable
    from .platofold_fusion import enumerate_donor_subsets, gated_sigma_fuse_np

    t0 = time.monotonic()
    log_key = "platofold_logs"
    MODEL_VOLUME.reload()
    CACHE_VOLUME.reload()

    recipe = resolve_platofold_recipe_from_params(params)
    if recipe.recipient not in CF_AF3_DONOR_MODELS:
        raise ValueError(
            f"Platofold CUDA supports recipients {sorted(CF_AF3_DONOR_MODELS)}, got {recipe.recipient!r}"
        )
    for d in recipe.donors:
        if d not in CF_AF3_DONOR_MODELS:
            raise ValueError(
                f"Platofold CUDA supports donors {sorted(CF_AF3_DONOR_MODELS)}, got {d!r}"
            )

    active = bool(
        params.get("calculate_actifptm", True)
        or params.get("download_confidence_data", True)
    )
    download_arrays = bool(params.get("download_confidence_data", True))

    cache_key = platofold_cache_key(params)
    cache_path = Path("/cache/platofold") / cache_key
    marker = cache_path / "_COMPLETE"
    if (
        not overwrite
        and marker.exists()
        and cache_supports(cache_path, active, download_arrays)
    ):
        msg = f"[platofold] Cache HIT: {cache_key} (recipe={recipe.name})"
        print(msg, flush=True)
        write_log_line(job_id, log_key, msg, "platofold")
        return [
            (path.relative_to(cache_path), path.read_bytes())
            for path in sorted(cache_path.rglob("*"))
            if path.is_file() and downloadable(path)
        ]

    use_msa = bool(params.get("use_msa", True))
    pair_msa = bool(params.get("pair_msa", True))
    msa_result = params.get("msa_result") if use_msa else None
    if use_msa and not msa_result:
        raise ValueError("Platofold requires shared MSAs when Use MSA is enabled")

    input_str = params["input_str"]
    input_name = params.get("input_name", "input")
    seed = int(params.get("seed", 42))
    chain_sequences = validate_protein_only_fasta(input_str, "Platofold")
    chain_ids = np.array(
        [c_idx for c_idx, seq in enumerate(chain_sequences) for _ in seq],
        dtype=np.int32,
    )
    seq_arg = ":".join(chain_sequences)
    before_raw = snapshot_raw_weight_dirs()

    import shutil

    tmp_base = None
    if Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free > 4 * 1024**3:
        tmp_base = "/dev/shm"
    with TemporaryDirectory(prefix="platofold_", dir=tmp_base) as directory:
        root = Path(directory)
        a3m_arg, paired_arg = prepare_cuda_msas(
            chain_sequences, msa_result, root / "msas", pair_msa=pair_msa
        )

        # 1. Extract donor trunks in native CUDA (cf-af3 --trunk-only)
        write_log_line(
            job_id,
            log_key,
            f"[platofold] Extracting {len(recipe.donors)} CUDA trunks: {recipe.donors} "
            f"(recipe={recipe.name}, {len(chain_sequences)} chains, {len(chain_ids)} aa, "
            f"msa={'paired+unpaired' if paired_arg else ('unpaired' if a3m_arg else 'none')})",
            "platofold",
        )
        trunks: dict[str, dict[str, Any]] = {}
        donor_timings: dict[str, float] = {}
        for donor in recipe.donors:
            t_data = extract_donor_trunk_local(
                donor=donor,
                chain_sequences=chain_sequences,
                a3m_arg=a3m_arg,
                paired_arg=paired_arg,
                seed=seed,
                work_dir=root / "trunks",
                chain_ids=chain_ids,
                job_id=job_id,
            )
            trunks[donor] = t_data
            donor_timings[donor] = t_data["extract_seconds"]
            write_log_line(
                job_id,
                log_key,
                f"[platofold] Donor {donor} trunk done in {t_data['extract_seconds']:.2f}s "
                f"(iface_sharpness={t_data['global_iface_conf']:.4f})",
                "platofold",
            )

        # Ensure recipient trunk is present if not already in donors
        if recipe.recipient not in trunks:
            trunks[recipe.recipient] = extract_donor_trunk_local(
                donor=recipe.recipient,
                chain_sequences=chain_sequences,
                a3m_arg=a3m_arg,
                paired_arg=paired_arg,
                seed=seed,
                work_dir=root / "trunks",
                chain_ids=chain_ids,
                job_id=job_id,
            )

        # 2. On-the-fly self-key ridge alignment into recipient space
        t_align0 = time.perf_counter()
        z_dst = trunks[recipe.recipient]["z"]
        s_dst = trunks[recipe.recipient]["s"]
        aligned: dict[str, tuple[Any, Any]] = {recipe.recipient: (z_dst, s_dst)}
        pair_cos: dict[str, float] = {}
        for donor in recipe.donors:
            if donor == recipe.recipient:
                continue
            za, sa, cos = _fit_selfkey_intra_np(
                trunks[donor]["z"],
                z_dst,
                trunks[donor]["s"],
                s_dst,
                chain_ids,
            )
            aligned[donor] = (za, sa)
            pair_cos[donor] = round(cos, 4)
        align_s = time.perf_counter() - t_align0
        write_log_line(
            job_id,
            log_key,
            f"[platofold] Self-key alignment done in {align_s * 1000:.1f} ms (pair_cos={pair_cos})",
            "platofold",
        )

        # 3. Decode all subsets through ONE warm cf-af3 recipient server (rc=1, MSA-free)
        subsets = (
            enumerate_donor_subsets(recipe.donors)
            if recipe.model_dropout
            else [("full", tuple(recipe.donors))]
        )
        rec_cf_model, _ = CF_AF3_DONOR_MODELS[recipe.recipient]
        ensure_weights_present(rec_cf_model)

        out_dir = root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        sub_dir = root / "subsets"
        sub_dir.mkdir(parents=True, exist_ok=True)

        subset_by_sample: dict[int, str] = {}
        sample_offset = 0
        decode_timings: dict[str, float] = {}

        with Af3Server(rec_cf_model, root / "srv_decode") as srv:
            for sub_idx, (sub_tag, subset_donors) in enumerate(subsets):
                sub_rc = (
                    0
                    if (
                        len(subset_donors) == 1
                        and subset_donors[0] == recipe.recipient
                        and recipe.recycle_cleanup == 0
                    )
                    else recipe.recycle_cleanup
                )
                zf, sf, _pw, _rw = gated_sigma_fuse_np(
                    z_list=[aligned[d][0] for d in subset_donors],
                    s_list=[aligned[d][1] for d in subset_donors],
                    sigmas=[trunks[d]["sigma_d"] for d in subset_donors],
                    contact_probs=[trunks[d]["contact_prob"] for d in subset_donors],
                    global_confs=[trunks[d]["global_iface_conf"] for d in subset_donors],
                    tau_sigma=recipe.tau_sigma,
                    tau_global=recipe.tau_global,
                )
                pref = sub_dir / f"sub_{sub_idx}"
                np.save(f"{pref}_single_embeddings.npy", sf)
                np.save(f"{pref}_pair_embeddings.npy", zf)

                raw_cif = sub_dir / f"sub_{sub_idx}.cif"
                # Note: omit --a3m so cleanup recycle is 100% MSA-free
                args = [
                    f"--sequence={seq_arg}",
                    f"--load-embeddings={pref}",
                    f"--cleanup-recycles={sub_rc}",
                    f"--steps={recipe.num_steps}",
                    f"--samples={recipe.num_samples}",
                    f"--seed={seed + sub_idx}",
                    f"--out={raw_cif}",
                ]
                if active or download_arrays:
                    args.append("--save-pae-logits")

                dt_dec, _out = srv.run(
                    args, job_id=job_id, log_key=log_key, method_name="platofold"
                )
                decode_timings[sub_tag] = round(dt_dec, 3)

                # Clean temporary embedding files for this subset immediately
                for suf in ("_single_embeddings.npy", "_pair_embeddings.npy"):
                    p_rm = Path(f"{pref}{suf}")
                    if p_rm.exists():
                        p_rm.unlink()

                stem = raw_cif.with_suffix("")
                for s_i in range(recipe.num_samples):
                    if recipe.num_samples == 1:
                        s_cif = raw_cif
                        s_base = stem
                    else:
                        s_base = Path(f"{stem}_sample{s_i}")
                        s_cif = Path(f"{s_base}.cif")
                    src_conf = Path(f"{s_base}_confidences.json")
                    src_sum = Path(f"{s_base}_summary_confidences.json")
                    src_logits = Path(f"{s_base}_pae_logits.npy")
                    adapt_af3_sample(
                        src_cif=s_cif,
                        src_conf_json=src_conf,
                        src_summary_json=src_sum,
                        src_pae_logits_npy=src_logits,
                        out_dir=out_dir,
                        input_name=input_name,
                        sample_idx=sample_offset,
                        expected_sequences=chain_sequences,
                        calculate_actifptm=active,
                        download_confidence_data=download_arrays,
                    )
                    # Free raw per-subset outputs from /dev/shm immediately to keep peak usage bounded
                    for p_rm in (s_cif, src_conf, src_sum, src_logits):
                        if p_rm.exists():
                            p_rm.unlink()
                    subset_by_sample[sample_offset] = sub_tag
                    sample_offset += 1

        # Release large donor/aligned trunk tensors before final caching and return
        trunks.clear()
        aligned.clear()

        commit_unpacked_weights_if_changed(before_raw)
        _annotate_consensus_scores(out_dir, recipe, subset_by_sample)

        diagnostics = {
            "runtime": COLABFOLD_CUDA_RUNTIME,
            "recipe": recipe.name,
            "donors": list(recipe.donors),
            "recipient": recipe.recipient,
            "n_subsets": len(subsets),
            "donor_timings_s": donor_timings,
            "align_seconds": round(align_s, 4),
            "pair_cosine": pair_cos,
            "decode_timings_s": decode_timings,
            "total_seconds": round(time.monotonic() - t0, 3),
        }
        (out_dir / "platofold_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2)
        )
        write_log_line(
            job_id,
            log_key,
            f"[platofold] Finished {len(subsets)} subsets in {diagnostics['total_seconds']:.2f}s",
            "platofold",
        )

        outputs = [
            (path.relative_to(out_dir), path.read_bytes())
            for path in sorted(out_dir.rglob("*"))
            if path.is_file() and downloadable(path)
        ]
        cache_path.mkdir(parents=True, exist_ok=True)
        for relative, payload in outputs:
            dest = cache_path / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)
        if download_arrays and not cache_supports(cache_path, True, True):
            raise ValueError(
                "Requested confidence arrays are missing from prediction outputs"
            )
        marker.touch()
        CACHE_VOLUME.commit()
        return outputs
