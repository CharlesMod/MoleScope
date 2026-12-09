"""Verify Zero-LOD Full-Atom Mass Instancing Atlas + Conservative Hi-Z Occluder Metadata."""

from __future__ import annotations

import numpy as np

from molescope.mass_crowd import _farthest_point_order, load_mass_crowd_assets


def test_mass_crowd_7_pdb_zero_lod_full_atoms():
    mc = load_mass_crowd_assets()
    assert len(mc.species_meta) == 7
    assert mc.atlas_xyzr.ndim == 2 and mc.atlas_xyzr.shape[1] == 4
    assert mc.atlas_rgba.shape == mc.atlas_xyzr.shape
    assert np.all(np.isfinite(mc.atlas_xyzr))
    assert np.all(np.isfinite(mc.atlas_rgba))
    assert np.all(mc.atlas_xyzr[:, 3] > 1.5)

    # Verify E. coli proteome fractions sum to 1.0 and 200k cell > 4.0 BILLION effective atoms
    assert abs(sum(s["share"] for s in mc.species_meta) - 1.0) < 1e-6
    eff_200k = sum(int(round(200_000 * s["share"])) * s["raw_atoms"] for s in mc.species_meta)
    assert eff_200k > 4_000_000_000, f"Expected >4B effective atoms, got {eff_200k:,}"

    # Verify every species has full real-PDB surface atoms (>= 300) and conservative inner occluder < r_bound
    for s in mc.species_meta:
        assert s["atoms"]["count"] >= 300
        assert 8.0 <= s["radius_occluder"] < s["radius_bound"]


def test_farthest_point_blue_noise_prefix_coverage():
    """Verify first 10% prefix of every species spans >= 75% of the molecule's 3D bounding extent."""
    mc = load_mass_crowd_assets()

    # Deterministic full permutation sanity check
    sample = mc.atlas_xyzr[:128, :3]
    ord_a = _farthest_point_order(sample, seed=42)
    ord_b = _farthest_point_order(sample, seed=42)
    assert np.array_equal(ord_a, ord_b)
    assert np.array_equal(np.sort(ord_a), np.arange(len(sample)))

    for s in mc.species_meta:
        off = s["atoms"]["offset"]
        cnt = s["atoms"]["count"]
        xyz = mc.atlas_xyzr[off : off + cnt, :3]
        k = max(2, int(round(cnt * 0.10)))
        full_ext = xyz.max(axis=0) - xyz.min(axis=0)
        pref_ext = xyz[:k].max(axis=0) - xyz[:k].min(axis=0)
        axis_ratios = pref_ext / np.maximum(full_ext, 1e-6)
        diag_ratio = float(np.linalg.norm(pref_ext) / max(float(np.linalg.norm(full_ext)), 1e-6))
        assert np.all(axis_ratios >= 0.75), (
            f"{s['key']} first 10% ({k}/{cnt}) axis coverage {axis_ratios.round(3)} < 0.75"
        )
        assert diag_ratio >= 0.75, (
            f"{s['key']} first 10% ({k}/{cnt}) 3D diagonal coverage {diag_ratio:.3f} < 0.75"
        )
