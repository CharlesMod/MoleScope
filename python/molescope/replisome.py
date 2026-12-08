"""Real experimental 4-PDB T7 DNA Replisome assembly (1T7P + 6N7V + 1NUI + 1JE5).

Aligns four real RCSB PDB structures onto a shared +X replication fork coordinate frame:
- `1T7P` (2.20 Å X-ray): T7 DNA Polymerase + Thioredoxin split into 3 functional domains:
    * Domain 0: Palm/Thumb + Thioredoxin Processivity Clamp (active site at x = -46 Å)
    * Domain 1: Articulating O-helix Fingers domain (Chain A res 480..570)
    * Domain 4: Real 3'->5' Proofreading Exonuclease domain (Chain A res 1..185; Asp5/Glu7/Asp65/Asp174)
- `6N7V` (3.80 Å cryo-EM): T7 gp4 Hexameric DNA Helicase ring (6 subunits, Domains 2 & 3)
  aligned coaxially along +X at x = +62 Å ahead of the polymerase.
- `1NUI` (1.80 Å X-ray): T7 gp4 Primase domain (Chain A) positioned at the N-terminal
  lagging-strand exit face of 6N7V to synthesize real RNA Okazaki primers.
- `1JE5` (1.90 Å X-ray): T7 gp2.5 ssDNA-Binding Protein (Chains A+B dimer) coating the
  displaced lagging-strand ssDNA loop peeling off the helicase.

Static crystal DNA chains are stripped so the microscope threads a live, causal, base-by-base
atomic B-DNA leading + lagging replication fork through all 4 experimental PDBs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from molescope.structure import (
    CACHE_DIR,
    FLAG_POCKET,
    FLAG_REACTIVE,
    FLAG_SHELL,
    Provenance,
    SphereSpecies,
    _make_species,
    fetch_rcsb_cif,
    parse_mmcif_heavy_atoms,
)


@dataclass
class ReplisomeAssembly:
    pol_provenance: Provenance
    hel_provenance: Provenance
    domains: list[SphereSpecies]
    active_site_center: np.ndarray  # (3,) Replicase catalytic site (x = -46, y = 0, z = 0)
    exo_site_center: np.ndarray  # (3,) Real 1T7P 3'->5' Exo catalytic Mg2+ pocket (Asp5/Glu7/Asp65/Asp174)
    helicase_center: np.ndarray  # (3,) Helicase ring center (x = +62, y = 0, z = 0)
    primase_site_center: np.ndarray  # (3,) Real 1NUI T7 gp4 Primase catalytic site on lagging exit
    ssb_center: np.ndarray  # (3,) Real 1JE5 T7 gp2.5 SSB dimer center coating lagging ssDNA
    fingers_pivot: np.ndarray  # (3,) Hinge pivot for 1T7P Fingers domain closing
    fingers_axis: np.ndarray  # (3,) Unit rotation axis for Fingers clamping
    total_source_atoms: int = 0


def _align_axis_to_x(axis: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix R mapping unit vector `axis` to +X = [1, 0, 0]."""
    u = np.asarray(axis, dtype=np.float64)
    u /= np.linalg.norm(u) + 1e-12
    target = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    c = float(np.dot(u, target))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        return np.diag([-1.0, -1.0, 1.0])
    v = np.cross(u, target)
    s = float(np.linalg.norm(v))
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def load_t7_replisome(cache_dir: Path = CACHE_DIR) -> ReplisomeAssembly:
    """Load and coaxially align real 1T7P + 6N7V + 1NUI + 1JE5 on the +X DNA replication fork."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. 1T7P: T7 DNA Polymerase (Replicase) + Thioredoxin (2.2 Å X-ray) ---
    d_pol = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1T7P", cache_dir), "1T7P")
    pol_prov: Provenance = d_pol["provenance"]

    # Real DNA primer (P) and template (T) define the exact physiological duplex axis
    m_p = d_pol["chains"] == "P"
    m_t = d_pol["chains"] == "T"
    dna_xyz = d_pol["xyz"][m_p | m_t]
    dna_c = dna_xyz.mean(axis=0)
    _, _, vt_p = np.linalg.svd(dna_xyz - dna_c)
    pol_axis = vt_p[0]

    # Direct pol_axis from Primer 5' -> Primer 3' (direction of synthesis, toward helicase = +X)
    p_rseq = d_pol["res_seqs"][m_p]
    p_xyz = d_pol["xyz"][m_p]
    p5 = p_xyz[p_rseq == p_rseq.min()].mean(axis=0)
    p3 = p_xyz[p_rseq == p_rseq.max()].mean(axis=0)
    if float(np.dot(p3 - p5, pol_axis)) < 0.0:
        pol_axis = -pol_axis

    # Exact incoming nucleotide / 3' catalytic active site
    m_dg3 = d_pol["res_names"] == "DG3"
    active_raw = d_pol["xyz"][m_dg3].mean(axis=0) if m_dg3.any() else p3

    R_pol = _align_axis_to_x(pol_axis)
    active_target = np.array([-46.0, 0.0, 0.0], dtype=np.float64)
    pol_xyz = ((d_pol["xyz"].astype(np.float64) - active_raw) @ R_pol.T + active_target).astype(
        np.float32
    )

    # Keep protein + catalytic Mg2+ (strip static crystal DNA chains P, T and crystal dNTP)
    m_pol_keep = (~m_p) & (~m_t) & (~np.isin(d_pol["res_names"], ["2DA", "DG3", "DTP", "TTP"]))
    # Split 1T7P into 3 real functional domains:
    #   Domain 0: Palm/Thumb + Thioredoxin clamp + catalytic Mg2+
    #   Domain 1: O-helix Fingers domain (Chain A residues 480..570)
    #   Domain 4: 3'->5' Proofreading Exonuclease domain (Chain A residues 1..185)
    m_fingers = (
        m_pol_keep
        & (d_pol["chains"] == "A")
        & (d_pol["res_seqs"] >= 480)
        & (d_pol["res_seqs"] <= 570)
    )
    m_exo = (
        m_pol_keep
        & (d_pol["chains"] == "A")
        & (d_pol["res_seqs"] >= 1)
        & (d_pol["res_seqs"] <= 185)
    )
    m_palm = m_pol_keep & (~m_fingers) & (~m_exo)

    # Exact experimental 1T7P Exo catalytic pocket (Asp5 / Glu7 / Asp65 / Asp174)
    m_exo_cat = m_exo & np.isin(d_pol["res_seqs"], [5, 7, 65, 174])
    exo_site = (
        pol_xyz[m_exo_cat].mean(axis=0).astype(np.float64)
        if m_exo_cat.any()
        else np.array([-68.2, 22.5, 23.4], dtype=np.float64)
    )

    # Fingers hinge pivot: base residues near 480 & 570
    m_hinge = m_fingers & ((d_pol["res_seqs"] <= 488) | (d_pol["res_seqs"] >= 562))
    fingers_pivot = (
        pol_xyz[m_hinge].mean(axis=0)
        if m_hinge.any()
        else np.array([-46.0, 14.0, 0.0], dtype=np.float32)
    )
    fingers_com = pol_xyz[m_fingers].mean(axis=0)
    v_fc = (fingers_com - fingers_pivot).astype(np.float64)
    v_fa = (active_target - fingers_pivot).astype(np.float64)
    f_ax = np.cross(v_fc, v_fa)
    f_ax /= np.linalg.norm(f_ax) + 1e-12

    # --- 2. 6N7V: T7 gp4 Hexameric DNA Helicase (3.8 Å cryo-EM) ---
    d_hel = parse_mmcif_heavy_atoms(fetch_rcsb_cif("6N7V", cache_dir), "6N7V")
    hel_prov: Provenance = d_hel["provenance"]

    m_ht = d_hel["chains"] == "T"
    ht_xyz = d_hel["xyz"][m_ht]
    ht_c = ht_xyz.mean(axis=0)
    _, _, vt_h = np.linalg.svd(ht_xyz - ht_c)
    hel_axis = vt_h[0]

    R_hel = _align_axis_to_x(hel_axis)
    hel_target = np.array([62.0, 0.0, 0.0], dtype=np.float64)
    hel_xyz = ((d_hel["xyz"].astype(np.float64) - ht_c) @ R_hel.T + hel_target).astype(np.float32)

    m_hel_keep = ~m_ht
    m_hel_ace = m_hel_keep & np.isin(d_hel["chains"], ["A", "C", "E"])
    m_hel_bdf = m_hel_keep & np.isin(d_hel["chains"], ["B", "D", "F"])

    # --- 3. 1NUI: Real T7 gp4 Primase (1.8 Å X-ray, Chain A) on lagging-strand exit of 6N7V ---
    d_pri = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1NUI", cache_dir), "1NUI")
    pri_prov: Provenance = d_pri["provenance"]
    m_pri_a = d_pri["chains"] == "A"
    pri_raw = d_pri["xyz"][m_pri_a].astype(np.float64)
    pri_c = pri_raw.mean(axis=0)
    primase_target = np.array([46.0, 56.0, 22.0], dtype=np.float64)
    pri_xyz = (pri_raw - pri_c + primase_target).astype(np.float32)

    # --- 4. 1JE5: Real T7 gp2.5 ssDNA-Binding Protein (1.9 Å X-ray, Chains A+B dimer) ---
    d_ssb = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1JE5", cache_dir), "1JE5")
    ssb_raw = d_ssb["xyz"].astype(np.float64)
    ssb_c = ssb_raw.mean(axis=0)
    # Align longest principal axis of gp2.5 dimer roughly along the displaced lagging ssDNA path
    _, _, vt_s = np.linalg.svd(ssb_raw - ssb_c)
    R_ssb = _align_axis_to_x(vt_s[0])
    ssb_target = np.array([-8.0, 68.0, 28.0], dtype=np.float64)
    ssb_xyz = ((ssb_raw - ssb_c) @ R_ssb.T + ssb_target).astype(np.float32)

    def _pack_dom(
        name: str, xyz: np.ndarray, rad: np.ndarray, chg: np.ndarray, prov: Provenance, site: np.ndarray
    ) -> SphereSpecies:
        dist = np.linalg.norm(xyz - site.astype(np.float32), axis=1)
        flags = np.full(len(xyz), FLAG_SHELL, dtype=np.uint32)
        flags[dist <= 16.0] |= FLAG_POCKET
        flags[dist <= 8.5] |= FLAG_REACTIVE
        return _make_species(name, xyz, rad, chg, flags, prov, recenter=True)

    dom0 = _pack_dom(
        "Pol_Palm_Clamp",
        pol_xyz[m_palm],
        d_pol["radii"][m_palm],
        d_pol["charges"][m_palm],
        pol_prov,
        active_target,
    )
    dom1 = _pack_dom(
        "Pol_Fingers",
        pol_xyz[m_fingers],
        d_pol["radii"][m_fingers],
        d_pol["charges"][m_fingers],
        pol_prov,
        active_target,
    )
    dom2 = _pack_dom(
        "Helicase_ACE",
        hel_xyz[m_hel_ace],
        d_hel["radii"][m_hel_ace],
        d_hel["charges"][m_hel_ace],
        hel_prov,
        hel_target,
    )
    dom3 = _pack_dom(
        "Helicase_BDF",
        hel_xyz[m_hel_bdf],
        d_hel["radii"][m_hel_bdf],
        d_hel["charges"][m_hel_bdf],
        hel_prov,
        hel_target,
    )
    dom4 = _pack_dom(
        "Pol_Exo_3to5",
        pol_xyz[m_exo],
        d_pol["radii"][m_exo],
        d_pol["charges"][m_exo],
        pol_prov,
        exo_site,
    )
    # Domain 5 combines real 1NUI T7 gp4 Primase (isPocket=true) + real 1JE5 gp2.5 SSB dimer (isReact=true)!
    comb_xyz = np.concatenate([pri_xyz, ssb_xyz], axis=0)
    comb_rad = np.concatenate([d_pri["radii"][m_pri_a], d_ssb["radii"]], axis=0)
    comb_chg = np.concatenate([d_pri["charges"][m_pri_a], d_ssb["charges"]], axis=0)
    comb_flags = np.empty(len(comb_xyz), dtype=np.uint32)
    comb_flags[: len(pri_xyz)] = FLAG_SHELL | FLAG_POCKET
    comb_flags[len(pri_xyz) :] = FLAG_SHELL | FLAG_REACTIVE
    dom5 = _make_species("Primase_1NUI_SSB_1JE5", comb_xyz, comb_rad, comb_chg, comb_flags, pri_prov, recenter=True)

    domains = [dom0, dom1, dom2, dom3, dom4, dom5]
    total_atoms = sum(len(d.pos_radius) for d in domains)

    return ReplisomeAssembly(
        pol_provenance=pol_prov,
        hel_provenance=hel_prov,
        domains=domains,
        active_site_center=active_target.astype(np.float32),
        exo_site_center=exo_site.astype(np.float32),
        helicase_center=hel_target.astype(np.float32),
        primase_site_center=primase_target.astype(np.float32),
        ssb_center=ssb_target.astype(np.float32),
        fingers_pivot=fingers_pivot.astype(np.float32),
        fingers_axis=f_ax.astype(np.float32),
        total_source_atoms=total_atoms,
    )
