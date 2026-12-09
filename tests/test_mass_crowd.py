"""Verify Zero-LOD Full-Atom Mass Instancing Atlas + Conservative Hi-Z Occluder Metadata."""

from __future__ import annotations

import numpy as np

from molescope.mass_crowd import load_mass_crowd_assets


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
