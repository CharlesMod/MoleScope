"""Verify Stage 1 Functional E. coli (Genome Reader + Atomic Dual Bilayers + Atomic B-DNA/RNA)."""

from __future__ import annotations

import numpy as np

from molescope.ecoli_anatomy import (
    ECOLI_HALF_X,
    ECOLI_R_IM,
    ECOLI_R_OM,
    ECOLI_R_PG,
    load_ecoli_stage1_anatomy,
)


def test_ecoli_stage1_atomic_bilayers_helices_and_genome():
    ec = load_ecoli_stage1_anatomy()
    assert ec.structure_atoms.ndim == 2 and ec.structure_atoms.shape[1] == 6
    assert np.all(np.isfinite(ec.structure_atoms))

    # Static structural frame holds Peptidoglycan wall (dom 1) and FtsZ/MreB cytoskeleton (dom 5)
    doms = ec.structure_atoms[:, 5].astype(np.uint32) & 0x7
    assert int(np.sum(doms == 1)) > 3000, "Missing Peptidoglycan cell wall"
    assert int(np.sum(doms == 5)) > 1000, "Missing FtsZ Z-ring / MreB cytoskeleton"
    assert ECOLI_R_IM < ECOLI_R_PG < ECOLI_R_OM

    # Verify all 7 Blue-Noise atomic templates: 2OMF, 6ALF, 2O97, OM_Bilayer, IM_Bilayer, BDNA_Helix, ssRNA_Strand
    tmpls = ec.meta["templates"]
    assert len(tmpls) == 7
    assert [t["key"] for t in tmpls] == [
        "OmpF", "RNAP", "HU", "OM_Bilayer", "IM_Bilayer", "BDNA_Helix", "ssRNA_Strand"
    ]
    assert ec.tmpl_xyzr.ndim == 2 and ec.tmpl_xyzr.shape[1] == 4
    assert ec.tmpl_rgba.shape == ec.tmpl_xyzr.shape
    for t in tmpls:
        off, cnt = t["atoms"]["offset"], t["atoms"]["count"]
        pts = ec.tmpl_xyzr[off : off + cnt, :3]
        p10 = pts[: max(12, cnt // 10)]
        full_span = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
        sub_span = np.linalg.norm(p10.max(axis=0) - p10.min(axis=0))
        assert sub_span >= 0.72 * full_span, f"{t['key']} 10% prefix failed blue-noise coverage"

    # Verify continuous dual lipid bilayer patch counts & atomic B-DNA / ssRNA segment counts
    ac = ec.meta["arch_counts"]
    assert ac["om_bilayer_patches"] >= 3500
    assert ac["im_bilayer_patches"] >= 3200
    assert ac["ompf_porins"] == 1400
    assert ac["bdna_helix_segments"] >= 800
    assert ac["ssrna_segments"] >= 1500
    assert ac["rnap_hubs"] >= 115
    assert ac["hu_dimers"] >= 300

    # Verify Genome Reader prespawns 30 real circular plasmids (pUC19 + p15A-sfGFP + pSC101-lacZ)
    assert ec.meta["plasmid_count"] == 30
    assert len(ec.meta["genome"]["plasmids"]) == 3
    assert len(ec.meta["genome"]["operons"]) == 10

    # Verify beads-on-a-string 70S polysomes (~600-800 ribosomes cleanly spaced along nascent mRNA)
    assert ec.polysome_ribos.ndim == 2 and ec.polysome_ribos.shape[1] == 5
    assert len(ec.polysome_ribos) >= 500
    assert np.all(np.isfinite(ec.polysome_ribos))
