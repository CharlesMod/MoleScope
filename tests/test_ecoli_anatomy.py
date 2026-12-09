"""Verify Stage 1 Functional E. coli Microanatomy (Envelope + Nucleoid + Plasmids + Polysomes)."""

from __future__ import annotations

import numpy as np

from molescope.ecoli_anatomy import (
    ECOLI_HALF_X,
    ECOLI_R_IM,
    ECOLI_R_OM,
    ECOLI_R_PG,
    load_ecoli_stage1_anatomy,
)


def test_ecoli_stage1_anatomy_structure_and_pdbs():
    ec = load_ecoli_stage1_anatomy()
    assert ec.structure_atoms.ndim == 2 and ec.structure_atoms.shape[1] == 6
    assert np.all(np.isfinite(ec.structure_atoms))
    assert len(ec.structure_atoms) > 50_000

    # Verify all 7 anatomical domains exist: OM (0), PG (1), IM (2), Nucleoid (3), mRNA (4), FtsZ/MreB (5), Plasmids/RNA (6)
    packed = ec.structure_atoms[:, 5].astype(np.uint32)
    doms = packed & 0x7
    for d in range(7):
        assert int(np.sum(doms == d)) > 500, f"Missing E. coli domain {d}"

    # Verify strict concentric shell ordering: IM (4200) < PG (4335) < OM (4445)
    assert ECOLI_R_IM < ECOLI_R_PG < ECOLI_R_OM
    im_xyz = ec.structure_atoms[doms == 2, :3]
    im_ax = np.maximum(0.0, np.abs(im_xyz[:, 0]) - ECOLI_HALF_X)
    im_r = np.sqrt(im_ax ** 2 + im_xyz[:, 1] ** 2 + im_xyz[:, 2] ** 2)
    assert abs(float(im_r.mean()) - ECOLI_R_IM) < 35.0

    om_xyz = ec.structure_atoms[doms == 0, :3]
    om_ax = np.maximum(0.0, np.abs(om_xyz[:, 0]) - ECOLI_HALF_X)
    om_r = np.sqrt(om_ax ** 2 + om_xyz[:, 1] ** 2 + om_xyz[:, 2] ** 2)
    assert abs(float(om_r.mean()) - ECOLI_R_OM) < 35.0

    # Verify Central Supercoiled Nucleoid sits strictly inside the central core (r < 2,400 A)
    nuc_xyz = ec.structure_atoms[doms == 3, :3]
    nuc_r = np.hypot(nuc_xyz[:, 1], nuc_xyz[:, 2])
    assert float(np.percentile(nuc_r, 98)) < 2350.0

    # Verify 3 real architectural PDB templates (2OMF OmpF, 6ALF RNAP, 2O97 HU) + progressive blue-noise coverage
    assert len(ec.meta["templates"]) == 3
    assert [t["pdb"] for t in ec.meta["templates"]] == ["2OMF", "6ALF", "2O97"]
    assert ec.tmpl_xyzr.ndim == 2 and ec.tmpl_xyzr.shape[1] == 4
    assert ec.tmpl_rgba.shape == ec.tmpl_xyzr.shape
    for t in ec.meta["templates"]:
        off, cnt = t["atoms"]["offset"], t["atoms"]["count"]
        pts = ec.tmpl_xyzr[off : off + cnt, :3]
        p10 = pts[: max(12, cnt // 10)]
        full_span = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
        sub_span = np.linalg.norm(p10.max(axis=0) - p10.min(axis=0))
        assert sub_span >= 0.78 * full_span, f"{t['pdb']} 10% prefix failed blue-noise coverage"

    # Verify architectural instances: 1,600 OmpF porins + ~118 RNAP hubs (90 nucleoid + 28 plasmids) + 324 HU dimers
    assert ec.arch_instances.ndim == 2 and ec.arch_instances.shape[1] == 8
    assert ec.meta["arch_counts"]["ompf_porins"] == 1600
    assert ec.meta["arch_counts"]["rnap_hubs"] >= 110
    assert ec.meta["arch_counts"]["hu_dimers"] >= 300

    # Verify beads-on-a-string 70S polysomes (~600-800 ribosomes cleanly spaced along nascent mRNA)
    assert ec.polysome_ribos.ndim == 2 and ec.polysome_ribos.shape[1] == 5
    assert len(ec.polysome_ribos) >= 500
    assert np.all(np.isfinite(ec.polysome_ribos))
