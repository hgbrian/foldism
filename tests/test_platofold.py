from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import foldism
from backends import confidence as package_confidence
from backends import platofold as platofold_backend
from backends.common import FOLDING_APPS, get_cache_key, get_cache_subdir
from backends.platofold_fusion import (
    DEFAULT_PLATOFOLD_RECIPE,
    DISTOGRAM_HEAD_SPECS,
    MODEL_SPECS,
    PLATOFOLD_MAP_SHA256,
    PLATOFOLD_RECIPES,
    align_trunk_np,
    compute_distogram_bin_centers,
    compute_distogram_entropy_np,
    compute_distogram_physical_stats_np,
    compute_global_interface_sharpness_np,
    enumerate_donor_subsets,
    fit_selfkey_align_np,
    gated_sigma_fuse_np,
    load_alignment_file,
    load_distogram_head_np,
    make_distogram_head_np,
    pack_trunk_payload,
    parse_alignment_npz,
    precision_fuse_np,
    rank_samples_by_consensus,
    required_alignment_files,
    resolve_recipe,
    s_features_from_z_np,
    unpack_trunk_payload,
    validate_alignment,
    verify_file_sha256,
)


def _make_ridge_npz_bytes(
    *,
    c_z_src: int,
    c_z_dst: int,
    c_s_in: int | None,
    c_s_dst: int | None,
    s_source: str = "native_s",
    seed: int = 0,
) -> bytes:
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {
        "z_off_mu_x": rng.normal(size=(c_z_src,)).astype(np.float64),
        "z_off_mu_y": rng.normal(size=(c_z_dst,)).astype(np.float64),
        "z_off_matrix": rng.normal(scale=0.1, size=(c_z_src, c_z_dst)).astype(
            np.float64
        ),
        "z_off_scale": np.array(1.0, dtype=np.float64),
        "z_has_diagonal": np.array(True),
        "z_diag_mu_x": rng.normal(size=(c_z_src,)).astype(np.float64),
        "z_diag_mu_y": rng.normal(size=(c_z_dst,)).astype(np.float64),
        "z_diag_matrix": rng.normal(scale=0.1, size=(c_z_src, c_z_dst)).astype(
            np.float64
        ),
        "z_diag_scale": np.array(1.0, dtype=np.float64),
        "s_source": np.array(s_source),
        "meta_json": np.array(json.dumps({"alpha": 1e-4})),
    }
    if c_s_in is not None and c_s_dst is not None:
        arrays.update(
            {
                "s_mu_x": rng.normal(size=(c_s_in,)).astype(np.float64),
                "s_mu_y": rng.normal(size=(c_s_dst,)).astype(np.float64),
                "s_matrix": rng.normal(scale=0.1, size=(c_s_in, c_s_dst)).astype(
                    np.float64
                ),
                "s_scale": np.array(1.0, dtype=np.float64),
            }
        )
    buf = BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def test_standalone_platofold_fusion_loads_on_its_own():
    path = Path(__file__).resolve().parents[1] / "backends" / "platofold_fusion.py"
    spec = importlib.util.spec_from_file_location("standalone_platofold_fusion", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        assert module.DEFAULT_PLATOFOLD_RECIPE == "platofold_3m_ptx"
    finally:
        sys.modules.pop(spec.name, None)


def test_parse_and_validate_combined_ridge_and_legacy_split_maps():
    raw = _make_ridge_npz_bytes(
        c_z_src=256,
        c_z_dst=448,
        c_s_in=768,
        c_s_dst=384,
        s_source="z_features",
        seed=1,
    )
    parsed = parse_alignment_npz(raw)
    assert validate_alignment(parsed, "esmfold2", "mol1") == "z_features"
    assert parsed["z_off"].matrix.shape == (256, 448)
    assert parsed["z_diag"].matrix.shape == (256, 448)
    assert parsed["s"].matrix.shape == (768, 384)
    assert parsed["meta"]["s_source"] == "z_features"

    # Legacy split format (off_* + diag_* in z archive, bare keys in s archive).
    z_buf, s_buf = BytesIO(), BytesIO()
    np.savez(
        z_buf,
        off_mu_x=np.zeros(256),
        off_mu_y=np.zeros(448),
        off_matrix=np.zeros((256, 448)),
        has_diagonal=np.array(True),
        diag_mu_x=np.zeros(256),
        diag_mu_y=np.zeros(448),
        diag_matrix=np.zeros((256, 448)),
    )
    np.savez(
        s_buf,
        mu_x=np.zeros(384),
        mu_y=np.zeros(384),
        matrix=np.eye(384),
        scale=np.array(1.0),
    )
    legacy = parse_alignment_npz(z_buf.getvalue(), s_buf.getvalue())
    assert validate_alignment(legacy, "protenix2", "mol1") == "native_s"


def test_alignment_validation_rejects_bad_shapes_and_sha256_mismatch(tmp_path):
    raw = _make_ridge_npz_bytes(
        c_z_src=256, c_z_dst=256, c_s_in=384, c_s_dst=384, seed=2
    )
    parsed = parse_alignment_npz(raw)
    with pytest.raises(ValueError, match="z_off matrix"):
        validate_alignment(parsed, "protenix2", "mol1")

    map_path = tmp_path / "protenix2_to_protenix2.npz"
    map_path.write_bytes(raw)
    good_sha = hashlib.sha256(raw).hexdigest()
    assert verify_file_sha256(map_path, good_sha) == good_sha
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file_sha256(map_path, "0" * 64)


def test_linear_alignment_applies_distinct_off_and_diag_maps_and_esm_s_synthesis():
    rng = np.random.default_rng(7)
    length = 6
    z_esm = rng.normal(size=(length, length, 256)).astype(np.float32)

    raw = _make_ridge_npz_bytes(
        c_z_src=256,
        c_z_dst=448,
        c_s_in=768,
        c_s_dst=384,
        s_source="z_features",
        seed=11,
    )
    maps = parse_alignment_npz(raw)
    maps["s_source"] = validate_alignment(maps, "esmfold2", "mol1")

    z_al, s_al = align_trunk_np(
        donor="esmfold2", recipient="mol1", z=z_esm, s=None, maps=maps
    )
    assert z_al.shape == (length, length, 448)
    assert s_al is not None and s_al.shape == (length, 384)

    # Verify exact off-diagonal (0, 1) and diagonal (2, 2) affine formulas.
    expected_off = maps["z_off"].mu_y + maps["z_off"].scale * (
        (z_esm[0, 1] - maps["z_off"].mu_x) @ maps["z_off"].matrix
    )
    expected_diag = maps["z_diag"].mu_y + maps["z_diag"].scale * (
        (z_esm[2, 2] - maps["z_diag"].mu_x) @ maps["z_diag"].matrix
    )
    np.testing.assert_allclose(z_al[0, 1], expected_off, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(z_al[2, 2], expected_diag, rtol=1e-5, atol=1e-5)

    # Verify ESMFold2 z -> s features = [diag(z), row_mean(z), col_mean(z)].
    feats = s_features_from_z_np(z_esm)
    assert feats.shape == (length, 768)
    np.testing.assert_allclose(feats[:, :256], np.diagonal(z_esm, axis1=0, axis2=1).T)
    np.testing.assert_allclose(feats[:, 256:512], z_esm.mean(axis=1))
    np.testing.assert_allclose(feats[:, 512:], z_esm.mean(axis=0))
    expected_s = maps["s"].mu_y + maps["s"].scale * (
        (feats - maps["s"].mu_x) @ maps["s"].matrix
    )
    np.testing.assert_allclose(s_al, expected_s, rtol=1e-5, atol=1e-5)

    # Identity passthrough for recipient == donor.
    z_same, s_same = align_trunk_np(
        donor="mol1", recipient="mol1", z=z_al, s=s_al, maps=None
    )
    np.testing.assert_array_equal(z_same, z_al)
    np.testing.assert_array_equal(s_same, s_al)


@pytest.mark.parametrize("model_key", ["esmfold2", "protenix2", "mol1", "opendde2"])
def test_distogram_entropy_and_contact_probabilities(model_key):
    spec = DISTOGRAM_HEAD_SPECS[model_key]
    n_bins, c_z = spec["n_bins"], spec["c_z"]
    length = 5

    # Zero weight + zero bias -> uniform distribution -> normalized entropy == 1.0.
    head_uniform = make_distogram_head_np(
        model_key,
        np.zeros((n_bins, c_z), dtype=np.float32),
        np.zeros((n_bins,), dtype=np.float32),
    )
    z = np.ones((length, length, c_z), dtype=np.float32)
    h_uni, cp_uni = compute_distogram_entropy_np(z, head_uniform)
    assert h_uni.shape == (length, length)
    np.testing.assert_allclose(h_uni, 1.0, atol=1e-5)
    expected_cp = float(
        (
            compute_distogram_bin_centers(spec["min_bin"], spec["max_bin"], n_bins)
            < 12.0
        ).mean()
    )
    np.testing.assert_allclose(cp_uni, expected_cp, atol=1e-5)

    # Bias peaked in bin 0 (< 12 A) -> entropy ~ 0 and contact_prob ~ 1.0.
    raw_bias = np.full((n_bins,), -20.0, dtype=np.float32)
    raw_bias[0] = 20.0
    head_sharp = make_distogram_head_np(
        model_key, np.zeros((n_bins, c_z), dtype=np.float32), raw_bias
    )
    assert head_sharp["bias"][0] == pytest.approx(20.0 * spec["bias_multiplier"])
    h_sharp, cp_sharp = compute_distogram_entropy_np(z, head_sharp)
    np.testing.assert_allclose(h_sharp, 0.0, atol=1e-5)
    np.testing.assert_allclose(cp_sharp, 1.0, atol=1e-5)


def test_precision_fusion_prefers_lower_entropy_and_handles_edge_cases():
    length, c_z, c_s = 6, 8, 4
    z0 = np.full((length, length, c_z), 1.0, dtype=np.float32)
    z1 = np.full((length, length, c_z), 5.0, dtype=np.float32)
    s0 = np.full((length, c_s), 2.0, dtype=np.float32)
    s1 = np.full((length, c_s), 6.0, dtype=np.float32)

    # Model 0 is sharp (low entropy 0.1), Model 1 is uncertain (high entropy 0.9).
    h0 = np.full((length, length), 0.1, dtype=np.float32)
    h1 = np.full((length, length), 0.9, dtype=np.float32)
    cp0 = np.full((length, length), 0.8, dtype=np.float32)
    cp1 = np.full((length, length), 0.2, dtype=np.float32)

    z_fused, s_fused, pair_w, res_w = precision_fuse_np(
        z_list=[z0, z1],
        s_list=[s0, s1],
        entropies=[h0, h1],
        contact_probs=[cp0, cp1],
        temperature=0.15,
    )
    np.testing.assert_allclose(pair_w.sum(axis=0), 1.0, atol=1e-6)
    np.testing.assert_allclose(res_w.sum(axis=0), 1.0, atol=1e-6)
    assert float(pair_w[0].mean()) > 0.99
    assert float(z_fused.mean()) < 1.05
    assert s_fused is not None and float(s_fused.mean()) < 2.05

    # Zero-contact fallback must stay finite and normalized.
    _, s_zero, _, res_w_zero = precision_fuse_np(
        z_list=[z0, z1],
        s_list=[s0, s1],
        entropies=[h0, h1],
        contact_probs=[np.zeros_like(cp0), np.zeros_like(cp1)],
        temperature=0.15,
    )
    assert s_zero is not None and np.isfinite(s_zero).all()
    np.testing.assert_allclose(res_w_zero.sum(axis=0), 1.0, atol=1e-6)

    # K = 1 returns exact identity.
    z_id, s_id, pw_id, rw_id = precision_fuse_np(
        z_list=[z0], s_list=[s0], entropies=[h0], contact_probs=[cp0], temperature=0.15
    )
    np.testing.assert_array_equal(z_id, z0)
    np.testing.assert_array_equal(s_id, s0)
    np.testing.assert_array_equal(pw_id, np.ones((1, length, length), dtype=np.float32))
    np.testing.assert_array_equal(rw_id, np.ones((1, length), dtype=np.float32))


def test_numpy_and_torch_fusion_parity_when_torch_installed():
    torch = pytest.importorskip("torch")
    from backends.platofold_fusion import (
        compute_distogram_entropy_torch,
        load_distogram_head_tensors,
        maps_to_torch,
        prepare_recipient_trunk_torch,
    )

    rng = np.random.default_rng(19)
    length = 7
    z_mol = rng.normal(size=(length, length, 448)).astype(np.float32)
    s_mol = rng.normal(size=(length, 384)).astype(np.float32)
    z_ptx = rng.normal(size=(length, length, 256)).astype(np.float32)
    s_ptx = rng.normal(size=(length, 384)).astype(np.float32)

    map_raw = _make_ridge_npz_bytes(
        c_z_src=256, c_z_dst=448, c_s_in=384, c_s_dst=384, seed=21
    )
    parsed_map = parse_alignment_npz(map_raw)
    parsed_map["s_source"] = validate_alignment(parsed_map, "protenix2", "mol1")

    head_buf = BytesIO()
    np.savez(
        head_buf,
        weight=rng.normal(scale=0.05, size=(64, 256)).astype(np.float32),
        effective_bias=rng.normal(scale=0.1, size=(64,)).astype(np.float32),
        bin_centers=compute_distogram_bin_centers(2.3125, 21.6875, 64),
    )
    head_np = load_distogram_head_np(head_buf.getvalue())
    head_t = load_distogram_head_tensors(
        head_buf.getvalue(), device=torch.device("cpu")
    )

    h_ptx_np, cp_ptx_np = compute_distogram_entropy_np(z_ptx, head_np)
    h_ptx_t, cp_ptx_t = compute_distogram_entropy_torch(torch.from_numpy(z_ptx), head_t)
    np.testing.assert_allclose(h_ptx_t.numpy(), h_ptx_np, atol=1e-5)
    np.testing.assert_allclose(cp_ptx_t.numpy(), cp_ptx_np, atol=1e-5)

    h_mol_np = rng.uniform(0.1, 0.9, size=(length, length)).astype(np.float32)
    cp_mol_np = rng.uniform(0.0, 1.0, size=(length, length)).astype(np.float32)
    z_ptx_al, s_ptx_al = align_trunk_np(
        donor="protenix2", recipient="mol1", z=z_ptx, s=s_ptx, maps=parsed_map
    )
    z_f_np, s_f_np, _, _ = precision_fuse_np(
        z_list=[z_mol, z_ptx_al],
        s_list=[s_mol, s_ptx_al],
        entropies=[h_mol_np, h_ptx_np],
        contact_probs=[cp_mol_np, cp_ptx_np],
        temperature=0.15,
    )

    recipe = resolve_recipe("platofold_2m_mol1", alignment_mode="saved", model_dropout=False)
    s_f_t, z_f_t, diag = prepare_recipient_trunk_torch(
        recipe=recipe,
        donor_payloads={
            "mol1": {
                "z": z_mol,
                "s": s_mol,
                "entropy": h_mol_np,
                "contact_prob": cp_mol_np,
            },
            "protenix2": {
                "z": z_ptx,
                "s": s_ptx,
                "entropy": h_ptx_np,
                "contact_prob": cp_ptx_np,
            },
        },
        maps_by_donor={
            "mol1": None,
            "protenix2": maps_to_torch(
                parsed_map, "protenix2", "mol1", torch.device("cpu")
            ),
        },
        device=torch.device("cpu"),
    )
    np.testing.assert_allclose(z_f_t.numpy(), z_f_np, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(s_f_t.numpy(), s_f_np, rtol=1e-4, atol=1e-4)
    assert diag["recipe"] == "platofold_2m_mol1"


def test_pack_trunk_payload_preserves_high_norm_mol1_s_without_fp16_overflow():
    z = np.ones((4, 4, 448), dtype=np.float32) * 3.5
    s = np.full((4, 384), 1.3e6, dtype=np.float32)  # exceeds float16 max (65504)
    h = np.full((4, 4), 0.4, dtype=np.float32)
    cp = np.full((4, 4), 0.7, dtype=np.float32)

    raw = pack_trunk_payload(donor="mol1", z=z, s=s, entropy=h, contact_prob=cp)
    unpacked = unpack_trunk_payload(raw)
    assert unpacked["donor"] == "mol1"
    assert unpacked["z"].dtype == np.float16
    assert unpacked["s"].dtype == np.float32
    assert np.isfinite(unpacked["s"]).all()
    np.testing.assert_allclose(unpacked["s"], s, rtol=1e-6)

    # Overflowing z automatically falls back to float32.
    z_huge = np.full((4, 4, 448), 1e5, dtype=np.float32)
    raw_huge = pack_trunk_payload(
        donor="mol1", z=z_huge, s=None, entropy=h, contact_prob=cp
    )
    unpacked_huge = unpack_trunk_payload(raw_huge)
    assert unpacked_huge["z"].dtype == np.float32
    assert unpacked_huge["s"] is None


def test_rank_samples_by_consensus_prefers_agreeing_cluster():
    base = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [0.0, 6.0, 0.0],
            [3.8, 6.0, 0.0],
        ],
        dtype=np.float64,
    )
    chains = np.array(["A", "A", "A", "B", "B"])
    rng = np.random.default_rng(42)
    cluster = [base + rng.normal(scale=0.05, size=base.shape) for _ in range(3)]
    outlier_a = base.copy()
    outlier_a[3:] += np.array([25.0, 0.0, 0.0])
    outlier_b = base.copy()
    outlier_b[3:] += np.array([-30.0, 15.0, 0.0])

    scores = rank_samples_by_consensus(
        [*cluster, outlier_a, outlier_b], chain_ids=chains
    )
    assert len(scores) == 5
    assert min(scores[:3]) > max(scores[3:])
    assert rank_samples_by_consensus([base], self_confidences=[0.88]) == [0.88]


def test_recipes_and_required_alignment_files():
    default = resolve_recipe()
    assert default.name == DEFAULT_PLATOFOLD_RECIPE == "platofold_3m_ptx"
    assert default.recipient == "protenix2"
    assert default.donors == ("mol1", "protenix2", "opendde2")
    assert default.alignment_mode == "selfkey"
    assert default.model_dropout is True
    assert default.recycle_cleanup == 1
    assert default.num_samples == 1
    assert default.consensus_weight == pytest.approx(0.5)
    assert default.confidence_weight == pytest.approx(0.5)
    assert required_alignment_files(default) == []

    subsets_3m = enumerate_donor_subsets(default.donors)
    assert len(subsets_3m) == 7
    assert subsets_3m[0] == ("mpo", ("mol1", "protenix2", "opendde2"))
    assert ("p", ("protenix2",)) in subsets_3m

    for name in PLATOFOLD_RECIPES:
        recipe = resolve_recipe(name)
        for rel in required_alignment_files(recipe):
            assert rel in PLATOFOLD_MAP_SHA256

    legacy = resolve_recipe("platofold_4m_ptx")
    assert legacy.alignment_mode == "saved"
    assert required_alignment_files(legacy) == [
        "alignments/mol1_to_protenix2_ridge.npz",
        "alignments/opendde2_to_protenix2_ridge.npz",
        "alignments/esmfold2_to_protenix2_ridge.npz",
    ]

    m2_mol1 = resolve_recipe("platofold_2m_ptx", recipient="mol1", alignment_mode="saved")
    assert m2_mol1.recipient == "mol1"
    assert required_alignment_files(m2_mol1) == [
        "alignments/protenix2_to_mol1_ridge.npz"
    ]

    with pytest.raises(ValueError, match="Unknown Platofold recipe"):
        resolve_recipe("nonexistent_recipe")
    with pytest.raises(ValueError, match="Unsupported Platofold recipient"):
        resolve_recipe("platofold_3m_ptx", recipient="esmfold2")
    with pytest.raises(ValueError, match="Duplicate donors"):
        resolve_recipe("platofold_2m_ptx", donors=("mol1", "mol1"))
    with pytest.raises(ValueError, match="temperature"):
        resolve_recipe("platofold_3m_ptx", temperature=0.0)


def test_selfkey_alignment_physical_sigma_and_model_dropout(tmp_path):
    rng = np.random.default_rng(123)
    length, d_src, d_dst, ds = 12, 16, 12, 8
    z_src = rng.normal(size=(length, length, d_src)).astype(np.float32)
    s_src = rng.normal(size=(length, ds)).astype(np.float32)
    true_w = rng.normal(scale=0.3, size=(d_src, d_dst)).astype(np.float32)
    true_b = rng.normal(size=(d_dst,)).astype(np.float32)
    z_dst = z_src @ true_w + true_b
    true_ws = rng.normal(scale=0.3, size=(ds, ds)).astype(np.float32)
    s_dst = s_src @ true_ws + 0.5

    z_al, s_al = fit_selfkey_align_np(z_src, z_dst, s_src, s_dst)
    assert z_al.shape == z_dst.shape
    assert s_al is not None and s_al.shape == s_dst.shape
    cos_z = float(
        np.dot(z_al.ravel(), z_dst.ravel())
        / (np.linalg.norm(z_al) * np.linalg.norm(z_dst))
    )
    assert cos_z > 0.99

    # Physical sigma_d + global interface gate must favor sharp confident donor.
    sig_sharp = np.full((length, length), 1.0, dtype=np.float32)
    sig_fuzzy = np.full((length, length), 6.0, dtype=np.float32)
    cp_sharp = np.full((length, length), 0.9, dtype=np.float32)
    cp_fuzzy = np.full((length, length), 0.1, dtype=np.float32)
    chains = np.array([0] * 6 + [1] * 6)
    g_sharp = compute_global_interface_sharpness_np(sig_sharp, cp_sharp, chain_ids=chains)
    g_fuzzy = compute_global_interface_sharpness_np(sig_fuzzy, cp_fuzzy, chain_ids=chains)
    assert g_sharp > g_fuzzy + 0.4

    # Verify PyTorch parity for on-the-fly alignment, physical sigma_d, and 7-subset fusion.
    torch = pytest.importorskip("torch")
    from backends.platofold_fusion import (
        compute_distogram_physical_stats_torch,
        fit_selfkey_align_torch,
        gated_sigma_fuse_torch,
        prepare_recipient_subsets_torch,
    )

    z_al_t, s_al_t = fit_selfkey_align_torch(
        torch.from_numpy(z_src),
        torch.from_numpy(z_dst),
        torch.from_numpy(s_src),
        torch.from_numpy(s_dst),
        out_dtype=torch.float32,
    )
    np.testing.assert_allclose(z_al_t.numpy(), z_al, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(s_al_t.numpy(), s_al, rtol=1e-4, atol=1e-4)

    z0 = np.ones((length, length, 4), dtype=np.float32)
    z1 = np.full((length, length, 4), 5.0, dtype=np.float32)
    zf, _, pw, _ = gated_sigma_fuse_np(
        z_list=[z0, z1],
        s_list=[None, None],
        sigmas=[sig_sharp, sig_fuzzy],
        contact_probs=[cp_sharp, cp_fuzzy],
        global_confs=[g_sharp, g_fuzzy],
    )
    zf_t, _, pw_t, _ = gated_sigma_fuse_torch(
        z_list=[torch.from_numpy(z0), torch.from_numpy(z1)],
        s_list=[None, None],
        sigmas=[torch.from_numpy(sig_sharp), torch.from_numpy(sig_fuzzy)],
        contact_probs=[torch.from_numpy(cp_sharp), torch.from_numpy(cp_fuzzy)],
        global_confs=[g_sharp, g_fuzzy],
    )
    np.testing.assert_allclose(zf_t.numpy(), zf, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pw_t.numpy(), pw, rtol=1e-5, atol=1e-5)
    assert float(pw[0].mean()) > 0.99
    assert float(zf.mean()) < 1.05

    # Physical sigma_d on 64-bin vs 96-bin peaked at bin 0 stays small and matches Torch.
    for mk in ("protenix2", "opendde2"):
        spec = DISTOGRAM_HEAD_SPECS[mk]
        bias = np.full((spec["n_bins"],), -20.0, dtype=np.float32)
        bias[0] = 20.0
        head = make_distogram_head_np(
            mk, np.zeros((spec["n_bins"], spec["c_z"]), dtype=np.float32), bias
        )
        head_t = {
            "weight": torch.from_numpy(head["weight"]),
            "bias": torch.from_numpy(head["bias"]),
            "sym_mode": head["sym_mode"],
            "bin_centers": torch.from_numpy(head["bin_centers"]),
            "contact_mask": torch.from_numpy(head["contact_mask"]),
        }
        z_zero = np.zeros((4, 4, spec["c_z"]), dtype=np.float32)
        sd, cp, ent = compute_distogram_physical_stats_np(z_zero, head)
        sd_t, cp_t, ent_t = compute_distogram_physical_stats_torch(
            torch.from_numpy(z_zero), head_t
        )
        np.testing.assert_allclose(sd_t.numpy(), sd, atol=1e-5)
        np.testing.assert_allclose(cp_t.numpy(), cp, atol=1e-5)
        np.testing.assert_allclose(ent_t.numpy(), ent, atol=1e-5)
        assert float(sd.max()) < 0.05
        assert float(cp.min()) > 0.99
        assert float(ent.max()) < 0.01

    # End-to-end 7-subset preparation for default platofold_3m_ptx recipe (no saved maps).
    rec_def = resolve_recipe()
    payloads = {
        "mol1": {
            "z": rng.normal(size=(6, 6, 448)).astype(np.float32),
            "s": rng.normal(size=(6, 384)).astype(np.float32),
            "sigma_d": rng.uniform(1.0, 5.0, size=(6, 6)).astype(np.float32),
            "entropy": rng.uniform(0.1, 0.9, size=(6, 6)).astype(np.float32),
            "contact_prob": rng.uniform(0.0, 1.0, size=(6, 6)).astype(np.float32),
        },
        "protenix2": {
            "z": rng.normal(size=(6, 6, 256)).astype(np.float32),
            "s": rng.normal(size=(6, 384)).astype(np.float32),
            "sigma_d": rng.uniform(1.0, 5.0, size=(6, 6)).astype(np.float32),
            "entropy": rng.uniform(0.1, 0.9, size=(6, 6)).astype(np.float32),
            "contact_prob": rng.uniform(0.0, 1.0, size=(6, 6)).astype(np.float32),
        },
        "opendde2": {
            "z": rng.normal(size=(6, 6, 512)).astype(np.float32),
            "s": rng.normal(size=(6, 512)).astype(np.float32),
            "sigma_d": rng.uniform(1.0, 5.0, size=(6, 6)).astype(np.float32),
            "entropy": rng.uniform(0.1, 0.9, size=(6, 6)).astype(np.float32),
            "contact_prob": rng.uniform(0.0, 1.0, size=(6, 6)).astype(np.float32),
        },
    }
    sub_states, sub_diag = prepare_recipient_subsets_torch(
        recipe=rec_def,
        donor_payloads=payloads,
        maps_by_donor=None,
        chain_ids=np.array([0, 0, 0, 1, 1, 1]),
        device=torch.device("cpu"),
    )
    assert len(sub_states) == 7
    assert sub_diag["alignment_mode"] == "selfkey"
    assert sub_diag["use_sigma_d"] is True
    for st in sub_states:
        assert st["z"].shape == (6, 6, 256)
        assert st["s"].shape == (6, 384)
        assert st["recycle_cleanup"] == (0 if st["donors"] == ["protenix2"] else 1)

    # Stage subset dump preserves UUID confidence_arrays filenames while reindexing samples.
    src_sub = tmp_path / "sub_2"
    dst_out = tmp_path / "out"
    (src_sub / "preds").mkdir(parents=True)
    (src_sub / "preds" / "job_sample_0.cif").write_text("cif2")
    (src_sub / "preds" / "job_summary_confidence_sample_0.json").write_text("{}")
    (src_sub / "deadbeef_sample_0_confidence_arrays.npz").write_bytes(b"npz")
    next_off = platofold_backend._stage_subset_dump(src_sub, dst_out, sample_offset=2)
    assert next_off == 3
    assert (dst_out / "preds" / "job_sample_2.cif").read_text() == "cif2"
    assert (dst_out / "preds" / "job_summary_confidence_sample_2.json").is_file()
    assert (dst_out / "deadbeef_sample_0_confidence_arrays.npz").is_file()


def test_cache_keys_version_recipe_maps_and_flags(monkeypatch):
    base = {"input_str": ">A\nMKVLWA\n>B\nGIVEQC\n", "use_msa": True}
    k_default = get_cache_key("platofold", base)
    k_single = get_cache_key("platofold", {**base, "recipe": "platofold_3m_single_ptx"})
    k_mol1 = get_cache_key("platofold", {**base, "recipe": "platofold_3m_mol1"})
    k_legacy = get_cache_key("platofold", {**base, "recipe": "platofold_4m_ptx"})
    k_no_msa = get_cache_key("platofold", {**base, "use_msa": False})
    k_no_arr = get_cache_key("platofold", {**base, "download_confidence_data": False})
    assert len({k_default, k_single, k_mol1, k_legacy, k_no_msa, k_no_arr}) == 6

    monkeypatch.setattr(platofold_backend, "PLATOFOLD_MAPS_REVISION", "v2-test-rev")
    assert get_cache_key("platofold", {**base, "recipe": "platofold_4m_ptx"}) != k_legacy
    assert get_cache_key("platofold", base) == k_default

    assert get_cache_key("protenix2", base) != get_cache_key(
        "protenix2", {**base, "use_msa": False}
    )
    assert get_cache_subdir("platofold") == "platofold"
    assert get_cache_subdir("protenix2") == "protenix2"


def test_foldism_wiring_best_sample_selection_and_downloadable_filter():
    assert "platofold" in FOLDING_APPS
    assert "protenix2" in FOLDING_APPS
    assert "platofold" in foldism.MSA_BACKENDS
    assert "protenix2" in foldism.MSA_BACKENDS

    # Platofold stays opt-in (not in default CLI algorithm list).
    assert "platofold" not in foldism._resolve_algorithms(None)
    assert foldism._resolve_algorithms("platofold,protenix2") == [
        "platofold",
        "protenix2",
    ]

    # Consensus score overrides ranking_score for Platofold best sample selection.
    outputs = [
        (Path("job_sample_0.cif"), b"cif0"),
        (
            Path("job_summary_confidence_sample_0.json"),
            json.dumps(
                {
                    "iptm": 0.9,
                    "ptm": 0.9,
                    "plddt": 90.0,
                    "ranking_score": 0.95,
                    "foldism_consensus_score": 0.40,
                }
            ).encode(),
        ),
        (Path("job_sample_1.cif"), b"cif1"),
        (
            Path("job_summary_confidence_sample_1.json"),
            json.dumps(
                {
                    "iptm": 0.85,
                    "ptm": 0.86,
                    "plddt": 88.0,
                    "ranking_score": 0.82,
                    "foldism_consensus_score": 0.91,
                }
            ).encode(),
        ),
    ]
    assert foldism._find_best_model_index("platofold", outputs) == 1
    assert foldism._find_best_model_index("protenix2", outputs) == 0

    best = foldism._select_best_model("platofold", outputs, use_msa=True)
    assert best["structure.cif"] == b"cif1"
    unified = json.loads(best["unified.json"])
    assert unified["method"] == "platofold"
    assert unified["ranking_score"] == pytest.approx(0.82)

    # Trunk .npz files and full_data are excluded from downloadable outputs.
    assert not package_confidence.downloadable(Path("esmfold2_trunk.npz"))
    assert not package_confidence.downloadable(Path("job_full_data_sample_0.json"))
    assert package_confidence.downloadable(Path("platofold_diagnostics.json"))
    assert package_confidence.downloadable(Path("job_sample_0_confidence_arrays.npz"))


def test_native_confidence_hook_supports_protenix2(monkeypatch):
    def fake_compute(
        configs,
        token_asym_id,
        atom_to_token_idx,
        atom_is_polymer,
        pae_logits,
        contact_probs,
    ):
        return [{"ranking_score": 0.8}], [{"token_pair_pae": []}]

    module = SimpleNamespace(
        compute_full_data_and_summary=fake_compute,
        get_bin_params=lambda cfg: {},
        get_bin_centers=lambda: np.array([1.0, 2.0]),
    )
    package_confidence.install_native(module, "protenix2")
    monkeypatch.setenv("FOLDISM_ACTIFPTM", "1")
    monkeypatch.delenv("FOLDISM_CONFIDENCE_DIR", raising=False)
    summaries, _ = module.compute_full_data_and_summary(
        configs=SimpleNamespace(loss=SimpleNamespace(pae=None)),
        token_asym_id=np.array([1, 1, 2, 2]),
        atom_to_token_idx=np.arange(4),
        atom_is_polymer=np.ones(4),
        pae_logits=np.zeros((1, 4, 4, 2), dtype=np.float32),
        contact_probs=np.full((4, 4), 0.5, dtype=np.float32),
    )
    assert "1:2" in summaries[0]["foldism_actifptm"]


def test_real_verified_ridge_maps_if_present_locally():
    check_dir = Path("/tmp/platofold_map_check")
    if not check_dir.is_dir():
        pytest.skip("Local verified ridge maps not present")
    for rel_path, expected_sha in PLATOFOLD_MAP_SHA256.items():
        path = check_dir / rel_path
        if not path.is_file():
            continue
        if rel_path.startswith("alignments/"):
            stem = path.name.removesuffix("_ridge.npz")
            src, dst = stem.split("_to_")
            loaded = load_alignment_file(path, src, dst, expected_sha256=expected_sha)
            assert loaded["z_off"].matrix.shape == (
                MODEL_SPECS[src].c_z,
                MODEL_SPECS[dst].c_z,
            )
        elif rel_path.startswith("distogram_heads/"):
            verify_file_sha256(path, expected_sha)
            head = load_distogram_head_np(path.read_bytes())
            model_key = path.stem
            assert head["weight"].shape == (
                DISTOGRAM_HEAD_SPECS[model_key]["n_bins"],
                DISTOGRAM_HEAD_SPECS[model_key]["c_z"],
            )


def test_paired_msa_formatting_and_cache_keys(tmp_path: Path):
    import re

    from backends.colabfold_cuda import prepare_cuda_msas
    from backends.common import (
        get_cache_key,
        parse_paired_a3m_entries,
        write_esmfold2_paired_a3ms,
        write_paired_a3ms,
    )

    seqs = ["ACDE", "FGHIK", "KLM"]
    # 3-chain pair.a3m: row 1 pairs all 3 chains; row 2 pairs chains 0 & 2 (chain 1 all gaps);
    # row 3 has only chain 0 non-gap (should be dropped as unpaired).
    pair_a3m = (
        "#4,5,3\t1,1,1\n"
        ">101\nACDE\n"
        ">UniRef100_A1\t10\nACDaE\n"
        ">UniRef100_A2\t10\nACDD\n"
        ">UniRef100_A3\t10\nACDF\n"
        "\x00>102\nFGHIK\n"
        ">UniRef100_B1\t10\nFGHIL\n"
        ">102\n-----\n"
        ">102\n-----\n"
        "\x00>103\nKLM\n"
        ">UniRef100_C1\t10\nKLN\n"
        ">UniRef100_C2\t10\nKLP\n"
        ">103\n---\n"
    )
    entries = parse_paired_a3m_entries(pair_a3m, 3)
    assert [len(entries[i]) for i in range(3)] == [4, 4, 4]

    pair_path = tmp_path / "pair.a3m"
    pair_path.write_text(pair_a3m)
    out_uniref = tmp_path / "uniref_paired"
    paired_paths = write_paired_a3ms(pair_path, seqs, out_uniref)
    assert set(paired_paths.keys()) == {0, 1, 2}

    uniref_re = re.compile(r"^UniRef100_[^_]+_([^_/]+)")
    c0_lines = paired_paths[0].read_text().splitlines()
    c1_lines = paired_paths[1].read_text().splitlines()
    c2_lines = paired_paths[2].read_text().splitlines()
    assert c0_lines == [
        ">query_0",
        "ACDE",
        ">UniRef100_PAIR_P1",
        "ACDaE",
        ">UniRef100_PAIR_P2",
        "ACDD",
    ]
    assert c1_lines == [">query_1", "FGHIK", ">UniRef100_PAIR_P1", "FGHIL"]
    assert c2_lines == [
        ">query_2",
        "KLM",
        ">UniRef100_PAIR_P1",
        "KLN",
        ">UniRef100_PAIR_P2",
        "KLP",
    ]
    for hdr in (c0_lines[2], c0_lines[4], c1_lines[2], c2_lines[2], c2_lines[4]):
        m = uniref_re.match(hdr[1:])
        assert m is not None and m.group(1).startswith("P")

    # ESMFold2 combined paired (key=N) + unpaired (key stripped) A3M
    u_paths = []
    for i, s in enumerate(seqs):
        p = tmp_path / f"u_{i}" / "merged.a3m"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f">101\n{s}\n>hit_{i} key=999\n{s}\n")
        u_paths.append(p)
    esm_paths = write_esmfold2_paired_a3ms(
        pair_path, u_paths, seqs, tmp_path / "esm_paired"
    )
    assert set(esm_paths.keys()) == {0, 1, 2}
    esm_c0 = esm_paths[0].read_text().splitlines()
    assert esm_c0[2] == ">pair_1 key=1"
    assert esm_c0[4] == ">pair_2 key=2"
    assert "key=" not in esm_c0[6]

    # CUDA MSA builder emits row-aligned per-chain paired A3Ms iff pair_msa=True
    fasta = ">A\nACDE\n>B\nFGHIK\n>C\nKLM\n"
    msa_result = {
        "unpaired": {s: str(u_paths[i].parent) for i, s in enumerate(seqs)},
        "paired_dir": str(tmp_path),
    }
    a3m_on, paired_on = prepare_cuda_msas(
        seqs, msa_result, tmp_path / "cuda_on", pair_msa=True
    )
    assert a3m_on is not None and len(a3m_on.split(",")) == 3
    assert paired_on is not None
    paired_files = [Path(p) for p in paired_on.split(",")]
    assert len(paired_files) == 3
    # Every chain has identical row count (query + 2 shared rows; chain 1 row 2 is gap-filled)
    assert paired_files[0].read_text().splitlines() == [
        ">query_0",
        "ACDE",
        ">pair_1",
        "ACDaE",
        ">pair_2",
        "ACDD",
    ]
    assert paired_files[1].read_text().splitlines() == [
        ">query_1",
        "FGHIK",
        ">pair_1",
        "FGHIL",
        ">pair_2",
        "-----",
    ]
    assert paired_files[2].read_text().splitlines() == [
        ">query_2",
        "KLM",
        ">pair_1",
        "KLN",
        ">pair_2",
        "KLP",
    ]

    a3m_off, paired_off = prepare_cuda_msas(
        seqs, msa_result, tmp_path / "cuda_off", pair_msa=False
    )
    assert a3m_off is not None and paired_off is None

    # Cache keys separate pair_msa=True vs pair_msa=False for every MSA backend
    for method in ("alphafold2", "esmfold2", "opendde", "mol1", "protenix2", "platofold"):
        k_on = get_cache_key(
            method, {"input_str": fasta, "use_msa": True, "pair_msa": True}
        )
        k_off = get_cache_key(
            method, {"input_str": fasta, "use_msa": True, "pair_msa": False}
        )
        assert k_on != k_off, f"{method} cache key did not separate pair_msa"


def test_colabfold_cuda_output_adapters_and_actifptm(tmp_path: Path):
    """Verify cf-af3, cf-ef2, and cf-af2 adapters produce valid Foldism schemas and actifpTM."""
    from backends.colabfold_cuda import (
        adapt_af2_outputs,
        adapt_af3_sample,
        adapt_ef2_sample,
        pdb_to_mmcif_text,
    )
    from backends.confidence import cache_supports

    pdb_text = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 85.00           C\n"
        "ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 88.00           C\n"
        "ATOM      3  CA  VAL B   1       0.000   5.000   0.000  1.00 90.00           C\n"
        "ATOM      4  CA  LEU B   2       3.800   5.000   0.000  1.00 92.00           C\n"
        "END\n"
    )
    raw_pdb = tmp_path / "raw.pdb"
    raw_pdb.write_text(pdb_text)
    raw_cif = tmp_path / "raw.cif"
    raw_cif.write_text(pdb_to_mmcif_text(raw_pdb))

    pae = np.full((4, 4), 2.0, dtype=np.float32)
    contacts = np.full((4, 4), 0.7, dtype=np.float32)
    pae_logits = np.zeros((4, 4, 64), dtype=np.float32)
    pae_logits[:, :, 2] = 6.0
    pae_npy = tmp_path / "raw_pae_logits.npy"
    np.save(pae_npy, pae_logits)
    pae_f32 = tmp_path / "raw_pae_logits.f32"
    pae_logits.tofile(pae_f32)

    conf_json = tmp_path / "raw_confidences.json"
    conf_json.write_text(
        json.dumps(
            {
                "pae": pae.tolist(),
                "contact_probs": contacts.tolist(),
                "token_plddts": [85.0, 88.0, 90.0, 92.0],
                "token_chain_ids": ["A", "A", "B", "B"],
                "token_res_ids": [1, 2, 1, 2],
            }
        )
    )
    summ_json = tmp_path / "raw_summary_confidences.json"
    summ_json.write_text(
        json.dumps(
            {
                "ptm": 0.85,
                "iptm": 0.80,
                "chain_pair_iptm": [[0.85, 0.80], [0.80, 0.85]],
                "mean_plddt": 88.75,
                "ranking_score": 0.81,
                "has_clash": False,
                "fraction_disordered": 0.0,
            }
        )
    )

    # 1. AF3 adapter (Protenix-v2 / Mol-1 / OpenDDE / Platofold)
    af3_out = tmp_path / "af3_out"
    adapt_af3_sample(
        src_cif=raw_cif,
        src_conf_json=conf_json,
        src_summary_json=summ_json,
        src_pae_logits_npy=pae_npy,
        out_dir=af3_out,
        input_name="dimer",
        sample_idx=0,
        expected_sequences=["AG", "VL"],
        calculate_actifptm=True,
        download_confidence_data=True,
    )
    assert cache_supports(af3_out, True, True)
    af3_sum = json.loads((af3_out / "dimer_summary_confidence_sample_0.json").read_text())
    assert af3_sum["interface_confidence"]["status"]["actifptm"] == ["complete"]
    assert 0.0 < af3_sum["interface_confidence"]["actifptm"][0] <= 1.0

    # 2. EF2 adapter (ESMFold2)
    ef2_out = tmp_path / "ef2_out"
    adapt_ef2_sample(
        src_pdb=raw_pdb,
        src_conf_json=conf_json,
        src_summary_json=summ_json,
        src_pae_logits_npy=pae_npy,
        out_dir=ef2_out,
        input_name="dimer",
        sample_idx=0,
        expected_sequences=["AG", "VL"],
        calculate_actifptm=True,
        download_confidence_data=True,
    )
    assert cache_supports(ef2_out, True, True)
    ef2_sc = json.loads((ef2_out / "dimer_sample_0_scores.json").read_text())
    assert 0.0 < ef2_sc["plddt"] <= 1.0
    assert ef2_sc["interface_confidence"]["status"]["actifptm"] == ["complete"]

    # 3. AF2 adapter (AlphaFold2)
    af2_out = tmp_path / "af2_out"
    adapt_af2_outputs(
        model_runs=[(1, raw_pdb)],
        out_dir=af2_out,
        jobname="dimer",
        is_complex=True,
        expected_sequences=["AG", "VL"],
        calculate_actifptm=True,
        download_confidence_data=True,
    )
    assert cache_supports(af2_out, True, True)


def test_colabfold_cuda_monomer_ranking_and_ef2_plddt_scale(tmp_path: Path):
    """Monomers must set iptm=None and ranking_score=ptm; EF2 must normalize 0-100 uniformly."""
    from backends.colabfold_cuda import (
        adapt_af3_sample,
        adapt_ef2_sample,
        pdb_to_mmcif_text,
    )
    from backends.confidence import cache_supports

    pdb_text = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.80           C\n"
        "ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00 92.00           C\n"
        "END\n"
    )
    raw_pdb = tmp_path / "mono.pdb"
    raw_pdb.write_text(pdb_text)
    raw_cif = tmp_path / "mono.cif"
    raw_cif.write_text(pdb_to_mmcif_text(raw_pdb))

    pae = np.full((2, 2), 1.5, dtype=np.float32)
    contacts = np.full((2, 2), 0.9, dtype=np.float32)
    pae_logits = np.zeros((2, 2, 64), dtype=np.float32)
    pae_logits[:, :, 2] = 5.0
    pae_npy = tmp_path / "mono_pae_logits.npy"
    np.save(pae_npy, pae_logits)

    conf_json = tmp_path / "mono_confidences.json"
    conf_json.write_text(
        json.dumps(
            {
                "pae": pae.tolist(),
                "contact_probs": contacts.tolist(),
                "token_plddts": [0.8, 92.0],
                "token_chain_ids": ["A", "A"],
                "token_res_ids": [1, 2],
            }
        )
    )
    summ_json = tmp_path / "mono_summary_confidences.json"
    summ_json.write_text(
        json.dumps(
            {
                "ptm": 0.97,
                "iptm": 0.0,
                "chain_pair_iptm": [[0.97]],
                "mean_plddt": 46.4,
                "ranking_score": 0.19,
                "has_clash": 0.0,
                "fraction_disordered": 0.0,
            }
        )
    )

    af3_out = tmp_path / "af3_mono"
    adapt_af3_sample(
        src_cif=raw_cif,
        src_conf_json=conf_json,
        src_summary_json=summ_json,
        src_pae_logits_npy=pae_npy,
        out_dir=af3_out,
        input_name="mono",
        sample_idx=0,
        expected_sequences=["AG"],
        calculate_actifptm=True,
        download_confidence_data=True,
    )
    assert cache_supports(af3_out, True, True)
    af3_sum = json.loads((af3_out / "mono_summary_confidence_sample_0.json").read_text())
    assert af3_sum["iptm"] is None
    assert af3_sum["ranking_score"] == pytest.approx(0.97)
    assert af3_sum["interface_confidence"]["pairs"] == []

    # Clash penalty is preserved on monomers
    clash_sum = tmp_path / "mono_clash_summary.json"
    clash_sum.write_text(
        json.dumps(
            {
                "ptm": 0.97,
                "iptm": 0.0,
                "mean_plddt": 90.0,
                "ranking_score": -99.81,
                "has_clash": 1.0,
            }
        )
    )
    af3_clash = tmp_path / "af3_clash"
    adapt_af3_sample(
        src_cif=raw_cif,
        src_conf_json=conf_json,
        src_summary_json=clash_sum,
        src_pae_logits_npy=pae_npy,
        out_dir=af3_clash,
        input_name="mono",
        sample_idx=0,
        expected_sequences=["AG"],
        calculate_actifptm=False,
        download_confidence_data=False,
    )
    clash_out = json.loads(
        (af3_clash / "mono_summary_confidence_sample_0.json").read_text()
    )
    assert clash_out["iptm"] is None
    assert clash_out["ranking_score"] == pytest.approx(-99.03)

    # EF2 must divide all tokens by 100 when sample is on 0-100 scale (even tokens <= 1.0)
    ef2_out = tmp_path / "ef2_mono"
    adapt_ef2_sample(
        src_pdb=raw_pdb,
        src_conf_json=conf_json,
        src_summary_json=summ_json,
        src_pae_logits_npy=pae_npy,
        out_dir=ef2_out,
        input_name="mono",
        sample_idx=0,
        expected_sequences=["AG"],
        calculate_actifptm=True,
        download_confidence_data=True,
    )
    ef2_sc = json.loads((ef2_out / "mono_sample_0_scores.json").read_text())
    assert ef2_sc["plddt"] == pytest.approx(0.464)
    assert ef2_sc["plddt_per_token"] == pytest.approx([0.008, 0.92])
    with np.load(ef2_out / ef2_sc["confidence_arrays_file"]) as npz:
        assert npz["pae_logits"].shape == (2, 2, 64)
        assert npz["contact_probs"].shape == (2, 2)
        assert npz["chain_ids"].shape == (2,)

