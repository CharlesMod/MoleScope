"""Verify 4-LOD real-PDB Mass Instancing Atlas (200k-500k+ E. coli proteome copies)."""

from __future__ import annotations

import numpy as np

from molescope.mass_crowd import load_mass_crowd_assets


def test_mass_crowd_7_pdb_4lod_atlas():
    mc = load_mass_crowd_assets()
    assert len(mc.species_meta) == 7
    assert mc.atlas_xyzr.ndim == 2 and mc.atlas_xyzr.shape[1] == 4
    assert mc.atlas_rgba.shape == mc.atlas_xyzr.shape
    assert np.all(np.isfinite(mc.atlas_xyzr))
    assert np.all(np.isfinite(mc.atlas_rgba))
    assert np.all(mc.atlas_xyzr[:, 3] > 1.0)

    # Verify E. coli proteome fractions sum to 1.0 and 200k cell > 4.0 BILLION effective atoms
    assert abs(sum(s["share"] for s in mc.species_meta) - 1.0) < 1e-6
    eff_200k = sum(int(round(200_000 * s["share"])) * s["raw_atoms"] for s in mc.species_meta)
    assert eff_200k > 4_000_000_000, f"Expected >4B effective atoms, got {eff_200k:,}"

    # Verify monotonic 4-tier LOD reduction (LOD0 > LOD1 > LOD2 > LOD3 == 1) for every PDB
    for s in mc.species_meta:
        counts = [l["count"] for l in s["lods"]]
        assert len(counts) == 4
        assert counts[0] > counts[1] > counts[2] > counts[3] == 1
