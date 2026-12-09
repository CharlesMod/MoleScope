"""Verify Stage B Full Mature Mammalian Mitochondrion (1 um, 7 Invaginated Cristae, 10 Real PDBs)."""

from __future__ import annotations

import numpy as np

from molescope.full_mito_stage_b import MITO_HALF_X, MITO_R_IBM, MITO_R_OMM, load_full_mito_stage_b


def test_full_mito_stage_b_cristae_and_proteome():
    fm = load_full_mito_stage_b()
    assert fm.structure_atoms.ndim == 2 and fm.structure_atoms.shape[1] == 6
    assert np.all(np.isfinite(fm.structure_atoms))
    assert len(fm.structure_atoms) > 40_000

    # Verify all 6 structural domains: OMM (0), IBM (1), 7 Cristae (2), MICOS (3), 6 mtDNA (4), mt-mRNA (5)
    doms = fm.structure_atoms[:, 5].astype(np.uint32) & 0x7
    for d in range(6):
        assert int(np.sum(doms == d)) > 200, f"Missing Stage B mito domain {d}"

    # Verify OMM sits outside IBM (~18 nm IMS gap)
    om_xyz = fm.structure_atoms[doms == 0, :3]
    om_ax = np.maximum(0.0, np.abs(om_xyz[:, 0]) - MITO_HALF_X)
    om_r = np.sqrt(om_ax ** 2 + om_xyz[:, 1] ** 2 + om_xyz[:, 2] ** 2)
    assert abs(float(om_r.mean()) - MITO_R_OMM) < 30.0

    ib_xyz = fm.structure_atoms[doms == 1, :3]
    ib_ax = np.maximum(0.0, np.abs(ib_xyz[:, 0]) - (MITO_HALF_X - 80.0))
    ib_r = np.sqrt(ib_ax ** 2 + ib_xyz[:, 1] ** 2 + ib_xyz[:, 2] ** 2)
    assert abs(float(ib_r.mean()) - MITO_R_IBM) < 30.0

    # Verify 10 real mitochondrial PDB species with > 2,700 copies and > 40M effective source atoms
    assert len(fm.meta["species"]) == 10
    assert fm.meta["total_copies"] >= 2700
    assert fm.meta["effective_atoms"] > 40_000_000
    assert fm.instances.shape == (fm.meta["total_copies"], 8)
    assert fm.tmpl_xyzr.ndim == 2 and fm.tmpl_xyzr.shape[1] == 4
    assert fm.tmpl_rgba.shape == fm.tmpl_xyzr.shape
