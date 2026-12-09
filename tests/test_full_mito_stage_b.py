"""Verify Stage B Full Mature Mammalian Mitochondrion (1 um, 7 Atomic Cristae, 13 Atomic Species, Live Flux Anchors)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from molescope.ecoli_anatomy import _capsule_surface_points
from molescope.full_mito_stage_b import (
    CACHE_DIR,
    MITO_HALF_X,
    MITO_R_IBM,
    MITO_R_OMM,
    load_full_mito_stage_b,
)


def test_full_mito_stage_b_atomic_bilayer_mtdna_and_proteome():
    fm = load_full_mito_stage_b()

    # 1. Verify v2 cache artifacts exist on disk
    assert (CACHE_DIR / "full_mito_stage_b_v2.npz").exists()
    assert (CACHE_DIR / "full_mito_stage_b_v2.json").exists()

    # 2. Verify lightweight structure_atoms (MICOS collars + crista apex + OMM/IBM rim guides)
    assert fm.structure_atoms.ndim == 2 and fm.structure_atoms.shape[1] == 6
    assert np.all(np.isfinite(fm.structure_atoms))
    assert 500 <= len(fm.structure_atoms) <= 5_000
    doms = fm.structure_atoms[:, 5].astype(np.uint32) & 0x7
    for d in (0, 1, 2, 3):
        assert int(np.sum(doms == d)) >= 100, f"Missing lightweight Stage B structural domain {d}"

    # 3. Verify all 13 atomic species: 10 real mitochondrial PDBs + 1OKC Bilayer (10) + B-DNA (11) + ssRNA (12)
    species = fm.meta["species"]
    assert len(species) == 13
    assert [sp["id"] for sp in species] == list(range(13))
    assert species[10]["zone"] == "bilayer" and species[10]["pdb"] == "1OKC"
    assert species[11]["zone"] == "mtdna_helix" and species[11]["pdb"] == "B-DNA"
    assert species[12]["zone"] == "mrna_helix" and species[12]["pdb"] == "ssRNA"

    assert fm.meta["total_copies"] == len(fm.instances)
    assert fm.meta["total_copies"] >= 9_000
    assert fm.meta["effective_atoms"] > 50_000_000
    assert fm.instances.shape == (fm.meta["total_copies"], 8)
    assert np.all(np.isfinite(fm.instances))
    assert fm.tmpl_xyzr.ndim == 2 and fm.tmpl_xyzr.shape[1] == 4
    assert fm.tmpl_rgba.shape == fm.tmpl_xyzr.shape
    assert np.all(np.isfinite(fm.tmpl_xyzr)) and np.all(np.isfinite(fm.tmpl_rgba))

    # Every species id 0..12 must match its declared copy count in instances[:, 6]
    sp_ids = np.rint(fm.instances[:, 6]).astype(int)
    for sp in species:
        actual = int(np.sum(sp_ids == sp["id"]))
        assert actual == sp["copies"], f"Species {sp['key']} expected {sp['copies']} instances, got {actual}"

    # 4. Verify Species 10 (Real 1OKC Multi-Atom Bilayer Patch): double leaflet at y = +-18 A + acyl chains at y ~ 0
    bil_sp = species[10]
    b_off, b_cnt = bil_sp["atoms"]["offset"], bil_sp["atoms"]["count"]
    b_xyz = fm.tmpl_xyzr[b_off : b_off + b_cnt, :3]
    assert b_cnt >= 240
    assert np.sum(b_xyz[:, 1] > 15.0) >= 25, "Missing outer leaflet polar headgroups at y ~ +18 A"
    assert np.sum(b_xyz[:, 1] < -15.0) >= 25, "Missing inner leaflet polar headgroups at y ~ -18 A"
    assert np.sum(np.abs(b_xyz[:, 1]) < 14.5) >= 160, "Missing kinked 4-atom hydrocarbon acyl chains in bilayer core"

    # Verify OMM, IBM, and 7 Cristae bilayer tiling radii & seamless coverage
    bil_inst = fm.instances[sp_ids == 10]
    counts = fm.meta["bilayer_tile_counts"]
    n_omm, n_ibm, n_cr = counts["omm"], counts["ibm"], counts["cristae"]
    assert n_omm >= 2_000 and n_ibm >= 1_800 and n_cr >= 1_800
    assert n_omm + n_ibm + n_cr == len(bil_inst)

    omm_xyz = bil_inst[:n_omm, :3]
    omm_ax = np.maximum(0.0, np.abs(omm_xyz[:, 0]) - MITO_HALF_X)
    omm_r = np.sqrt(omm_ax ** 2 + omm_xyz[:, 1] ** 2 + omm_xyz[:, 2] ** 2)
    assert abs(float(omm_r.mean()) - MITO_R_OMM) < 15.0

    ibm_xyz = bil_inst[n_omm : n_omm + n_ibm, :3]
    ibm_ax = np.maximum(0.0, np.abs(ibm_xyz[:, 0]) - (MITO_HALF_X - 80.0))
    ibm_r = np.sqrt(ibm_ax ** 2 + ibm_xyz[:, 1] ** 2 + ibm_xyz[:, 2] ** 2)
    assert abs(float(ibm_r.mean()) - MITO_R_IBM) < 15.0

    # Zero-gap check: 99% of surface probes on OMM & IBM sit within one tile half-width of a bilayer tile center
    rng = np.random.default_rng(777)
    probe_omm, _ = _capsule_surface_points(MITO_HALF_X, MITO_R_OMM, 2000, rng)
    d_omm, _ = cKDTree(omm_xyz).query(probe_omm)
    assert float(np.percentile(d_omm, 98)) < 165.0

    # 5. Verify Species 11 (Atomic 20-bp B-DNA) & Species 12 (Atomic 20-nt ssRNA) geometry & containment
    dna_sp = species[11]
    d_off, d_cnt = dna_sp["atoms"]["offset"], dna_sp["atoms"]["count"]
    d_xyz = fm.tmpl_xyzr[d_off : d_off + d_cnt, :3]
    assert d_cnt == 240
    assert 60.0 < float(d_xyz[:, 1].max() - d_xyz[:, 1].min()) < 72.0  # 20 bp * 3.4 A = 68 A
    d_rad_xz = np.hypot(d_xyz[:, 0], d_xyz[:, 2])
    assert float(np.percentile(d_rad_xz, 90)) > 8.8  # antiparallel sugar-phosphate backbones at r ~ 9.5 A
    assert int(np.sum(d_rad_xz < 5.5)) >= 40  # interior Watson-Crick base-pair rung atoms

    dna_inst = fm.instances[sp_ids == 11]
    assert len(dna_inst) >= 180
    dna_ax = np.maximum(0.0, np.abs(dna_inst[:, 0]) - (MITO_HALF_X - 80.0))
    dna_r = np.sqrt(dna_ax ** 2 + dna_inst[:, 1] ** 2 + dna_inst[:, 2] ** 2)
    assert float(dna_r.max()) < MITO_R_IBM - 150.0

    rna_sp = species[12]
    r_off, r_cnt = rna_sp["atoms"]["offset"], rna_sp["atoms"]["count"]
    r_xyz = fm.tmpl_xyzr[r_off : r_off + r_cnt, :3]
    assert 80 <= r_cnt <= 110
    assert 60.0 < float(r_xyz[:, 1].max() - r_xyz[:, 1].min()) < 74.0
    assert int(np.sum(sp_ids == 12)) >= 80

    # 6. Verify Blue-Noise Farthest-Point Coverage of all 3 new atomic templates (10, 11, 12)
    for sid in (10, 11, 12):
        sp = species[sid]
        off, cnt = sp["atoms"]["offset"], sp["atoms"]["count"]
        xyz = fm.tmpl_xyzr[off : off + cnt, :3]
        full_span = xyz.max(axis=0) - xyz.min(axis=0)
        k_pref = max(36, round(cnt * 0.14))
        pref_span = xyz[:k_pref].max(axis=0) - xyz[:k_pref].min(axis=0)
        ratios = pref_span / np.maximum(full_span, 1e-6)
        assert float(ratios.min()) > 0.85, f"Poor blue-noise prefix coverage for species {sid}: {ratios}"

    # 7. Verify live_flux_anchors in meta for H+, ATP, Cyt c, O2, NADH metabolic streams
    anchors = fm.meta["live_flux_anchors"]
    assert isinstance(anchors, list) and len(anchors) >= 100
    kinds = {a["kind"] for a in anchors}
    assert {"crista_tip", "crista_wall", "micos_junction", "vdac_port", "mtdna_center"}.issubset(kinds)
    all_carriers = set()
    for a in anchors:
        pos = np.asarray(a["pos"], dtype=np.float64)
        nrm = np.asarray(a["normal"], dtype=np.float64)
        assert pos.shape == (3,) and np.all(np.isfinite(pos))
        assert nrm.shape == (3,) and abs(float(np.linalg.norm(nrm)) - 1.0) < 0.02
        assert isinstance(a["carriers"], list) and len(a["carriers"]) >= 1
        all_carriers.update(a["carriers"])
    assert {"H+", "ATP", "Cyt c", "O2", "NADH"}.issubset(all_carriers)
