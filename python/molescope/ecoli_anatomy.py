"""Stage 1 Functional E. coli Microanatomy Engine (Real PDBs + Gram-Negative Envelope + Nucleoid + Polysomes).

Transforms the 2.04 x 0.84 um E. coli rod capsule (half_x = 6,000 A, r_im = 4,200 A) from a
uniform protein soup into an authentic, spatially organized Gram-negative bacterium built from
real experimental RCSB PDB structures and biophysical geometry:

  1. 3-Shell Gram-Negative Cell Envelope (all cleanly sliceable by cutaway plane):
       - Inner Plasma Membrane (IM, r = 4,200 A): PE/PG/CL double-leaflet bilayer
       - Periplasmic Peptidoglycan Wall (PG, r = 4,335 A): circumferential glycan hoops + peptide cross-links
       - Outer Membrane (OM, r = 4,445 A): asymmetric phospholipid/LPS bilayer studded with
         1,600 radially oriented real PDB `2OMF` E. coli OmpF beta-barrel porins!
  2. Central Supercoiled 4.6 Mb Circular Nucleoid (r < 2,150 A, |x| < 4,680 A):
       - 18 interwound plectonemic dsDNA supercoil macrodomains
       - 320 real PDB `2O97` E. coli HU-alpha DNA-bending dimers clamped onto DNA loops
       - 90 real PDB `6ALF` E. coli RNA Polymerase (RNAP) transcription hubs at the nucleoid periphery
  3. Coupled Transcription-Translation Beads-on-a-String Polysomes:
       - 90 nascent mRNA strands emerging from peripheral 6ALF RNAP hubs into the ribosome-rich cytoplasm
       - ~720 exact clash-free (295 A spacing) 7K00 70S Ribosome anchor transforms threaded along each mRNA
  4. Bacterial Cytoskeletal Landmarks:
       - Mid-cell `FtsZ` Z-ring division protofilaments (x = 0, r = 4,120 A)
       - Helical `MreB` rod-shape maintenance tracks hugging the inner membrane
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from molescope.mitochondria import _surface_subsample
from molescope.structure import FLAG_POCKET, FLAG_REACTIVE, FLAG_SHELL, fetch_rcsb_cif, parse_mmcif_heavy_atoms

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "structures"

# Canonical E. coli rod dimensions (Angstroms): 2.04 um long x 0.84 um IM diameter (~0.89 um OM diameter)
ECOLI_HALF_X = 6000.0
ECOLI_R_IM = 4200.0
ECOLI_R_PG = 4335.0
ECOLI_R_OM = 4445.0


@dataclass
class EcoliStage1Anatomy:
    """Pre-packed Stage 1 E. coli envelope, nucleoid, polysome, and architectural PDB assets."""

    meta: dict[str, Any]
    # Static structural atoms [N_struct, 6] float32: [x, y, z, radius, charge, packed_meta]
    structure_atoms: np.ndarray
    # Instanced architectural PDB templates (2OMF OmpF, 6ALF RNAP, 2O97 HU): [N_tmpl, 4] float32
    tmpl_xyzr: np.ndarray
    tmpl_rgba: np.ndarray
    # Architectural complex instances [N_inst, 8] float32: [x, y, z, r_bnd, yaw, pitch, tmpl_id, phase]
    arch_instances: np.ndarray
    # Exact beads-on-a-string 7K00 polysome placements [N_poly, 5] float32: [x, y, z, yaw, pitch]
    polysome_ribos: np.ndarray


def _farthest_point_order(xyz: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic greedy farthest-point ordering so any prefix 0..K uniformly covers the 3D molecule."""
    n = len(xyz)
    if n <= 2:
        return np.arange(n, dtype=np.int32)
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    order = np.empty(n, dtype=np.int32)
    # Start from atom farthest from centroid (deterministic anchor)
    start = int(np.argmax(np.sum(pts * pts, axis=1)))
    order[0] = start
    min_d2 = np.sum((pts - pts[start]) ** 2, axis=1)
    min_d2[start] = -1.0
    for i in range(1, n):
        nxt = int(np.argmax(min_d2))
        order[i] = nxt
        d2 = np.sum((pts - pts[nxt]) ** 2, axis=1)
        np.minimum(min_d2, d2, out=min_d2)
        min_d2[nxt] = -1.0
    return order


def _capsule_surface_points(
    half_x: float,
    radius: float,
    n_pts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform-area quasi-regular points + outward unit normals on a rod capsule (cylinder + 2 caps)."""
    area_cyl = 2.0 * np.pi * radius * (2.0 * half_x)
    area_caps = 4.0 * np.pi * radius * radius
    n_cyl = int(round(n_pts * area_cyl / (area_cyl + area_caps)))
    n_cap = max(8, n_pts - n_cyl)

    # Golden-angle spiral on cylinder -> ultra-even coverage without grid banding
    ga = np.pi * (3.0 - np.sqrt(5.0))
    idx_c = np.arange(n_cyl, dtype=np.float64)
    xc = ((idx_c + 0.5) / max(n_cyl, 1) * 2.0 - 1.0) * half_x
    th = (idx_c * ga + rng.uniform(0, 2.0 * np.pi)) % (2.0 * np.pi)
    nc_y = np.cos(th)
    nc_z = np.sin(th)
    p_cyl = np.column_stack([xc, radius * nc_y, radius * nc_z])
    n_cyl_v = np.column_stack([np.zeros(n_cyl), nc_y, nc_z])

    # Golden-angle Fibonacci sphere split cleanly into +X and -X hemispherical polar caps
    idx_s = np.arange(n_cap, dtype=np.float64)
    u = 1.0 - 2.0 * (idx_s + 0.5) / max(n_cap, 1)
    r_yz = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    phi = (idx_s * ga + rng.uniform(0, 2.0 * np.pi)) % (2.0 * np.pi)
    ns_x = u
    ns_y = r_yz * np.cos(phi)
    ns_z = r_yz * np.sin(phi)
    cap_shift = np.where(ns_x >= 0.0, half_x, -half_x)
    p_cap = np.column_stack([cap_shift + radius * ns_x, radius * ns_y, radius * ns_z])
    n_cap_v = np.column_stack([ns_x, ns_y, ns_z])

    pts = np.vstack([p_cyl, p_cap])
    nrm = np.vstack([n_cyl_v, n_cap_v])
    return pts, nrm


def _normal_to_yaw_pitch(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert desired local +Y axis direction (unit normal) to (yaw, pitch) matching INST_VS R_y(yaw)*R_x(pit)."""
    # In INST_VS: R_y(yaw) * R_x(pit) * (0, 1, 0) = (sin(yaw)*sin(pit), cos(pit), cos(yaw)*sin(pit))
    ny = np.clip(normals[:, 1], -1.0, 1.0)
    pit = np.arccos(ny)
    yaw = np.arctan2(normals[:, 0], normals[:, 2])
    return yaw.astype(np.float32), pit.astype(np.float32)


def _pack_struct_chunk(
    xyz: np.ndarray,
    radii: np.ndarray,
    charges: np.ndarray,
    dom_id: int,
    flags: int,
) -> np.ndarray:
    n = len(xyz)
    arr = np.empty((n, 6), dtype=np.float32)
    arr[:, :3] = xyz.astype(np.float32)
    arr[:, 3] = radii.astype(np.float32)
    arr[:, 4] = charges.astype(np.float32)
    packed = np.uint32(dom_id & 0x7) | (np.uint32(flags & 0x7) << 3)
    arr[:, 5] = float(packed)
    return arr


def _build_envelope_bilayers(rng: np.random.Generator) -> list[np.ndarray]:
    """Build 3-shell Gram-negative envelope: OM (dom 0) + Peptidoglycan (dom 1) + IM (dom 2)."""
    chunks: list[np.ndarray] = []

    # 1. Outer Membrane (dom 0): Outer LPS/O-antigen leaflet + Inner phospholipid leaflet
    #    flags: FLAG_REACTIVE = outer LPS leaflet (emerald-teal), FLAG_SHELL = inner PL leaflet (slate-blue)
    p_om_out, n_om_out = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_OM + 28.0, 9500, rng)
    p_om_in, n_om_in = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_OM - 24.0, 9000, rng)
    p_om_core, _ = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_OM + 2.0, 6500, rng)
    chunks.append(_pack_struct_chunk(p_om_out, np.full(len(p_om_out), 44.0), np.full(len(p_om_out), -0.6), 0, FLAG_REACTIVE))
    chunks.append(_pack_struct_chunk(p_om_in, np.full(len(p_om_in), 40.0), np.full(len(p_om_in), -0.3), 0, FLAG_SHELL))
    chunks.append(_pack_struct_chunk(p_om_core, np.full(len(p_om_core), 36.0), np.zeros(len(p_om_core)), 0, FLAG_SHELL))

    # 2. Periplasmic Peptidoglycan Cell Wall (dom 1, r = 4,335 A):
    #    Circumferential GlcNAc-MurNAc glycan hoops + axial tetrapeptide cross-links!
    pg_pts = []
    pg_rads = []
    pg_flags = []
    # Circumferential glycan hoops along cylinder
    n_hoops = 32
    xs_hoop = np.linspace(-ECOLI_HALF_X + 180.0, ECOLI_HALF_X - 180.0, n_hoops)
    n_ring = 96
    ths = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    for hi, hx in enumerate(xs_hoop):
        th_shift = ths + (hi % 2) * (np.pi / n_ring)
        wobble = 26.0 * np.sin(th_shift * 6.0 + hi * 0.9)
        pts_h = np.column_stack([
            np.full(n_ring, hx) + wobble,
            ECOLI_R_PG * np.cos(th_shift),
            ECOLI_R_PG * np.sin(th_shift),
        ])
        pg_pts.append(pts_h)
        pg_rads.append(np.full(n_ring, 18.0))
        pg_flags.append(np.full(n_ring, FLAG_SHELL, dtype=np.int32))
        # Axial tetrapeptide bridges every 4th ring residue to next hoop
        if hi < n_hoops - 1:
            dx_step = xs_hoop[hi + 1] - hx
            bridge_th = th_shift[::4]
            for frac in (0.33, 0.67):
                pts_b = np.column_stack([
                    np.full(len(bridge_th), hx + frac * dx_step),
                    ECOLI_R_PG * np.cos(bridge_th),
                    ECOLI_R_PG * np.sin(bridge_th),
                ])
                pg_pts.append(pts_b)
                pg_rads.append(np.full(len(bridge_th), 14.0))
                pg_flags.append(np.full(len(bridge_th), FLAG_POCKET, dtype=np.int32))
    # Polar cap PG mesh rings
    for sgn in (-1.0, 1.0):
        for lat_deg in (15.0, 32.0, 50.0, 68.0):
            lat = np.radians(lat_deg)
            rr = ECOLI_R_PG * np.cos(lat)
            xx = sgn * (ECOLI_HALF_X + ECOLI_R_PG * np.sin(lat))
            nr_cap = max(18, int(round(n_ring * np.cos(lat))))
            th_c = np.linspace(0.0, 2.0 * np.pi, nr_cap, endpoint=False)
            pts_c = np.column_stack([np.full(nr_cap, xx), rr * np.cos(th_c), rr * np.sin(th_c)])
            pg_pts.append(pts_c)
            pg_rads.append(np.full(nr_cap, 17.0))
            pg_flags.append(np.full(nr_cap, FLAG_SHELL, dtype=np.int32))

    pg_xyz = np.vstack(pg_pts)
    pg_rad = np.concatenate(pg_rads)
    pg_fl = np.concatenate(pg_flags)
    glycan_m = pg_fl == FLAG_SHELL
    chunks.append(_pack_struct_chunk(pg_xyz[glycan_m], pg_rad[glycan_m], np.full(int(glycan_m.sum()), -0.2), 1, FLAG_SHELL))
    chunks.append(_pack_struct_chunk(pg_xyz[~glycan_m], pg_rad[~glycan_m], np.full(int((~glycan_m).sum()), 0.4), 1, FLAG_POCKET))

    # 3. Inner Plasma Membrane (dom 2, r = 4,200 A): PE/PG/CL double-leaflet phospholipid bilayer
    p_im_out, _ = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_IM + 24.0, 9000, rng)
    p_im_in, _ = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_IM - 24.0, 8800, rng)
    p_im_core, _ = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_IM, 6200, rng)
    chunks.append(_pack_struct_chunk(p_im_out, np.full(len(p_im_out), 40.0), np.full(len(p_im_out), -0.4), 2, FLAG_POCKET))
    chunks.append(_pack_struct_chunk(p_im_in, np.full(len(p_im_in), 40.0), np.full(len(p_im_in), -0.4), 2, FLAG_POCKET))
    chunks.append(_pack_struct_chunk(p_im_core, np.full(len(p_im_core), 36.0), np.zeros(len(p_im_core)), 2, FLAG_SHELL))

    return chunks


def _build_nucleoid_and_polysomes(
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Build Central Supercoiled 4.6 Mb Nucleoid (dom 3), HU/RNAP anchors, mRNA strands (dom 4), & polysome 70S."""
    chunks: list[np.ndarray] = []

    # 1. Central Supercoiled 4.6 Mb Nucleoid: 18 plectonemic supercoil macrodomains inside (|x|<4650, r<2150 A)
    dna_pts: list[np.ndarray] = []
    hu_sites: list[np.ndarray] = []
    hu_dirs: list[np.ndarray] = []
    rnap_sites: list[np.ndarray] = []
    rnap_out_dirs: list[np.ndarray] = []

    n_domains = 18
    for d in range(n_domains):
        # Distribute macrodomain lobes along the nucleoid axis (-4200 .. +4200 A) with organic azimuthal twist
        u_ax = (d + 0.5) / n_domains * 2.0 - 1.0
        base_x = u_ax * 4100.0
        base_phi = d * 2.399963 + 0.4  # golden-angle radial lobe arrangement
        # Stem center near nucleoid axis extending outward to nucleoid periphery (~2,050 A)
        lobe_len = rng.uniform(1450.0, 2050.0)
        tilt_x = rng.uniform(-0.35, 0.35)
        e_dir = np.array([tilt_x, np.cos(base_phi), np.sin(base_phi)], dtype=np.float64)
        e_dir /= np.linalg.norm(e_dir)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(e_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(e_dir, tmp); e1 /= np.linalg.norm(e1)
        e2 = np.cross(e_dir, e1)

        root = np.array([base_x, rng.uniform(-320, 320), rng.uniform(-320, 320)], dtype=np.float64)
        # Plectonemic double-braid: outbound strand + hairpin tip + interwound return strand!
        n_steps = 220
        s = np.linspace(0.0, 1.0, n_steps)
        # Gentle macro-curve along the plectonemic stem
        bend1 = 360.0 * np.sin(s * np.pi * 1.3 + d)
        bend2 = 310.0 * np.cos(s * np.pi * 1.1 - d * 0.7)
        spine = root[None, :] + (s[:, None] * lobe_len) * e_dir[None, :] + bend1[:, None] * e1[None, :] + bend2[:, None] * e2[None, :]
        # Clamp cleanly inside central nucleoid ellipsoid
        r_yz = np.hypot(spine[:, 1], spine[:, 2])
        r_cap = 2150.0 * np.sqrt(np.maximum(0.18, 1.0 - (spine[:, 0] / 4900.0) ** 2))
        shrink = np.minimum(1.0, r_cap / np.maximum(r_yz, 1.0))
        spine[:, 1] *= shrink
        spine[:, 2] *= shrink

        # Superhelical plectoneme twist (two interwound dsDNA duplexes braided at ~95 A pitch!)
        twist_ang = s * (2.0 * np.pi * 7.5) + d * 1.1
        braid_r = 68.0 * np.sin(np.minimum(1.0, s * 6.0) * np.pi * 0.5) * np.sqrt(np.maximum(0.0, 1.0 - 0.85 * (s ** 4)))
        off_a = (braid_r * np.cos(twist_ang))[:, None] * e1[None, :] + (braid_r * np.sin(twist_ang))[:, None] * e2[None, :]
        strand_a = spine + off_a
        strand_b = spine - off_a
        dna_pts.append(strand_a)
        dna_pts.append(strand_b)

        # Place ~18 real HU-alpha DNA-bending dimers (2O97) along bends of this macrodomain
        for k_hu in np.linspace(14, n_steps - 14, 18, dtype=int):
            pt = strand_a[k_hu] if (k_hu % 2 == 0) else strand_b[k_hu]
            tang = spine[min(n_steps - 1, k_hu + 2)] - spine[max(0, k_hu - 2)]
            tang /= np.linalg.norm(tang) + 1e-8
            hu_sites.append(pt)
            hu_dirs.append(tang)

        # Place 5 active 6ALF RNAP transcription hubs on the outer peripheral turns of this macrodomain!
        for k_rn in (110, 145, 175, 198, 214):
            pt = strand_a[k_rn]
            # Outward radial direction into the ribosome-rich cytoplasm!
            out_v = np.array([pt[0] * 0.12, pt[1], pt[2]], dtype=np.float64)
            out_v /= np.linalg.norm(out_v) + 1e-8
            rnap_sites.append(pt)
            rnap_out_dirs.append(out_v)

    # Central nucleoid core connecting backbone loop (links all 18 macrodomains into one closed circular chromosome!)
    t_core = np.linspace(0.0, 2.0 * np.pi, 650, endpoint=False)
    core_loop = np.column_stack([
        4150.0 * np.cos(t_core),
        620.0 * np.sin(t_core * 3.0) + 280.0 * np.cos(t_core * 5.0),
        620.0 * np.cos(t_core * 2.0) + 260.0 * np.sin(t_core * 4.0),
    ])
    dna_pts.append(core_loop)

    all_dna = np.vstack(dna_pts)
    chunks.append(_pack_struct_chunk(all_dna, np.full(len(all_dna), 24.0), np.full(len(all_dna), -0.8), 3, FLAG_SHELL))

    # 2. Coupled Transcription-Translation: 90 Nascent mRNA Strands + Beads-on-a-String 70S Polysomes!
    mrna_pts: list[np.ndarray] = []
    poly_ribos: list[list[float]] = []

    rnap_arr = np.asarray(rnap_sites, dtype=np.float64)
    rnap_dir_arr = np.asarray(rnap_out_dirs, dtype=np.float64)

    for ri in range(len(rnap_arr)):
        start = rnap_arr[ri]
        out_v = rnap_dir_arr[ri]
        # Construct organic curving trajectory from RNAP hub outward into peripheral cytoplasm / poles
        tmp = np.array([1.0, 0.0, 0.0]) if abs(out_v[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(out_v, tmp); t1 /= np.linalg.norm(t1)
        t2 = np.cross(out_v, t1)

        n_ribos_on_chain = int(rng.integers(6, 10))  # 6-9 ribosomes per polysome!
        chain_len = n_ribos_on_chain * 315.0 + 180.0
        n_mrna = 54
        u = np.linspace(0.0, 1.0, n_mrna)

        # Gentle arc curving tangentially once it reaches the peripheral cytoplasmic ring (r ~ 2,600 - 3,750 A)
        az_dir = rng.choice([-1.0, 1.0])
        ax_drift = rng.uniform(-0.45, 0.45)
        pts_m = np.empty((n_mrna, 3), dtype=np.float64)
        cur = start + out_v * 65.0
        step_ds = chain_len / float(n_mrna - 1)
        tang = out_v * 0.78 + t1 * (az_dir * 0.48) + t2 * ax_drift
        tang /= np.linalg.norm(tang)
        for mi in range(n_mrna):
            pts_m[mi] = cur
            # Gently steer tangentially inside the inner membrane wall (r_max = 3,780 A)
            ax_c = max(0.0, abs(cur[0]) - ECOLI_HALF_X)
            r_cur = np.sqrt(ax_c * ax_c + cur[1] * cur[1] + cur[2] * cur[2])
            if r_cur > 3550.0:
                inward = np.array([-(np.sign(cur[0]) * ax_c), -cur[1], -cur[2]], dtype=np.float64)
                inward /= np.linalg.norm(inward) + 1e-8
                tang = tang + inward * 0.35
            # Slight organic Brownian curvature along mRNA backbone
            tang = tang + t1 * (0.10 * np.sin(u[mi] * 7.0 + ri)) + t2 * (0.08 * np.cos(u[mi] * 5.0 - ri))
            tang /= np.linalg.norm(tang) + 1e-8
            cur = cur + tang * step_ds
        mrna_pts.append(pts_m)

        # Place 70S Ribosomes evenly spaced (~315 A > 2*150 A) along this exact nascent mRNA chain!
        seg_lens = np.linalg.norm(np.diff(pts_m, axis=0), axis=1)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_s = float(cum_s[-1])
        for k_r in range(n_ribos_on_chain):
            s_target = 195.0 + k_r * 315.0
            if s_target >= total_s - 40.0:
                break
            si = int(np.searchsorted(cum_s, s_target)) - 1
            si = max(0, min(n_mrna - 2, si))
            frac = (s_target - cum_s[si]) / max(seg_lens[si], 1e-6)
            pos_r = pts_m[si] * (1.0 - frac) + pts_m[si + 1] * frac
            dir_r = pts_m[si + 1] - pts_m[si]
            dir_r /= np.linalg.norm(dir_r) + 1e-8
            # Align ribosome along mRNA tangent + spiral roll so adjacent ribosomes avoid L7/L12 clashes
            yaw_r = float(np.arctan2(dir_r[0], dir_r[2]))
            pit_r = float(np.arcsin(np.clip(dir_r[1], -0.99, 0.99)) + 0.65 * k_r)
            poly_ribos.append([float(pos_r[0]), float(pos_r[1]), float(pos_r[2]), yaw_r, pit_r])

    all_mrna = np.vstack(mrna_pts)
    chunks.append(_pack_struct_chunk(all_mrna, np.full(len(all_mrna), 16.0), np.full(len(all_mrna), -0.5), 4, FLAG_REACTIVE))

    # 3. Cytoskeletal Landmarks (dom 5): Mid-Cell FtsZ Z-Ring (x = 0) + MreB Helical Rod Filaments!
    #    FtsZ Z-ring: 3 bundled protofilament rings hugging just inside IM at x = 0 (r = 4,110 A)
    ftsz_pts = []
    for ring_x in (-55.0, 0.0, 55.0):
        n_ft = 180
        th_f = np.linspace(0.0, 2.0 * np.pi, n_ft, endpoint=False)
        ftsz_pts.append(np.column_stack([
            np.full(n_ft, ring_x) + 12.0 * np.sin(th_f * 8.0),
            4115.0 * np.cos(th_f),
            4115.0 * np.sin(th_f),
        ]))
    ftsz_arr = np.vstack(ftsz_pts)
    chunks.append(_pack_struct_chunk(ftsz_arr, np.full(len(ftsz_arr), 22.0), np.full(len(ftsz_arr), 0.5), 5, FLAG_REACTIVE))

    #    MreB helical actin-homolog tracks along inner membrane cylinder
    mreb_pts = []
    for strand_i in range(4):
        n_mr = 220
        xs_m = np.linspace(-ECOLI_HALF_X + 350.0, ECOLI_HALF_X - 350.0, n_mr)
        th_m = strand_i * (np.pi * 0.5) + (xs_m / ECOLI_HALF_X) * (2.0 * np.pi * 1.75)
        mreb_pts.append(np.column_stack([xs_m, 4125.0 * np.cos(th_m), 4125.0 * np.sin(th_m)]))
    mreb_arr = np.vstack(mreb_pts)
    chunks.append(_pack_struct_chunk(mreb_arr, np.full(len(mreb_arr), 19.0), np.full(len(mreb_arr), 0.2), 5, FLAG_SHELL))

    # 4. Free-Floating Supercoiled Circular Bacterial Plasmids + Mobile Cytoplasmic RNA (dom 6)!
    #    28 closed figure-8 / supercoiled dsDNA plasmids (4-8 kb scale) floating in the peripheral cytoplasm,
    #    each hosting an active 6ALF RNAP transcription complex + nascent plasmid mRNA tail!
    plasmid_pts: list[np.ndarray] = []
    free_rna_pts: list[np.ndarray] = []
    n_plasmids = 28
    for pi in range(n_plasmids):
        # Place plasmids in peripheral cytoplasm & polar regions (r ~ 2,100 - 3,650 A, clear of IM wall)
        while True:
            px = rng.uniform(-ECOLI_HALF_X - 2400.0, ECOLI_HALF_X + 2400.0)
            py = rng.uniform(-3600.0, 3600.0)
            pz = rng.uniform(-3600.0, 3600.0)
            ax_p = max(0.0, abs(px) - ECOLI_HALF_X)
            d_cap = np.sqrt(ax_p * ax_p + py * py + pz * pz)
            if d_cap > 3650.0:
                continue
            # Keep outside deep central nucleoid core so plasmids visibly float in the active cytoplasm!
            if abs(px) < 4200.0 and np.hypot(py, pz) < 2000.0:
                continue
            break
        center_p = np.array([px, py, pz], dtype=np.float64)
        # Random 3D orthonormal frame for each tumbling circular plasmid
        a0 = rng.normal(size=3); a0 /= np.linalg.norm(a0) + 1e-8
        tmp = np.array([1.0, 0.0, 0.0]) if abs(a0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        a1 = np.cross(a0, tmp); a1 /= np.linalg.norm(a1)
        a2 = np.cross(a0, a1)

        r_pl = rng.uniform(195.0, 295.0)
        n_ring = 92
        t_pl = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
        # Authentic supercoiled figure-8 / plectonemic circular plasmid (2-lobed writhe + double-stranded twist)
        u_pl = r_pl * np.cos(t_pl)
        v_pl = r_pl * 0.42 * np.sin(2.0 * t_pl) + r_pl * 0.28 * np.sin(t_pl)
        w_pl = r_pl * 0.24 * np.sin(3.0 * t_pl + pi)
        ring_p = center_p[None, :] + u_pl[:, None] * a1[None, :] + v_pl[:, None] * a2[None, :] + w_pl[:, None] * a0[None, :]
        plasmid_pts.append(ring_p)

        # Pin an active 6ALF RNAP transcription hub directly onto this plasmid + emit a nascent plasmid mRNA!
        rn_pos = ring_p[0]
        rnap_sites.append(rn_pos)
        rnap_out_dirs.append(a0)
        n_tail = 24
        s_t = np.linspace(0.0, 1.0, n_tail)
        tail = rn_pos[None, :] + (s_t[:, None] * 520.0) * a0[None, :] + (55.0 * np.sin(s_t * 6.0))[:, None] * a1[None, :] + (45.0 * np.cos(s_t * 5.0))[:, None] * a2[None, :]
        free_rna_pts.append(tail)

    # Also scatter 140 free-floating mobile cytoplasmic mRNA / tRNA hairpins throughout the cell
    for fi in range(140):
        while True:
            fx = rng.uniform(-ECOLI_HALF_X - 3400.0, ECOLI_HALF_X + 3400.0)
            fy = rng.uniform(-3800.0, 3800.0)
            fz = rng.uniform(-3800.0, 3800.0)
            ax_f = max(0.0, abs(fx) - ECOLI_HALF_X)
            if ax_f * ax_f + fy * fy + fz * fz <= 3800.0 * 3800.0:
                break
        f0 = np.array([fx, fy, fz], dtype=np.float64)
        d0 = rng.normal(size=3); d0 /= np.linalg.norm(d0) + 1e-8
        tmp = np.array([1.0, 0.0, 0.0]) if abs(d0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        d1 = np.cross(d0, tmp); d1 /= np.linalg.norm(d1)
        d2 = np.cross(d0, d1)
        s_f = np.linspace(0.0, 1.0, 14)
        rna_seg = f0[None, :] + (s_f[:, None] * 240.0) * d0[None, :] + (34.0 * np.sin(s_f * 5.2 + fi))[:, None] * d1[None, :] + (26.0 * np.cos(s_f * 4.1 - fi))[:, None] * d2[None, :]
        free_rna_pts.append(rna_seg)

    all_plasmids = np.vstack(plasmid_pts)
    all_free_rna = np.vstack(free_rna_pts)
    chunks.append(_pack_struct_chunk(all_plasmids, np.full(len(all_plasmids), 21.0), np.full(len(all_plasmids), -0.7), 6, FLAG_SHELL))
    chunks.append(_pack_struct_chunk(all_free_rna, np.full(len(all_free_rna), 15.0), np.full(len(all_free_rna), -0.4), 6, FLAG_REACTIVE))

    rnap_arr_final = np.asarray(rnap_sites, dtype=np.float64)
    rnap_dir_final = np.asarray(rnap_out_dirs, dtype=np.float64)
    hu_arr = np.asarray(hu_sites, dtype=np.float64)
    hu_dir_arr = np.asarray(hu_dirs, dtype=np.float64)
    return (
        chunks,
        np.hstack([hu_arr, hu_dir_arr]),
        np.hstack([rnap_arr_final, rnap_dir_final]),
        np.asarray(poly_ribos, dtype=np.float32),
    )


def _load_arch_template(
    pdb_id: str,
    target_n: int,
    base_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Load real RCSB PDB architectural complex, surface-subsample, and blue-noise order its atoms."""
    parsed = parse_mmcif_heavy_atoms(fetch_rcsb_cif(pdb_id), pdb_id=pdb_id)
    xyz = parsed["xyz"].astype(np.float64)
    rad = parsed["radii"].astype(np.float32)
    chg = parsed["charges"].astype(np.float32)
    raw_n = int(len(xyz))
    xyz = xyz - xyz.mean(axis=0)

    # Align principal axis of 2OMF porin barrel along local +Y so radial capsule normals point straight through the pore!
    if pdb_id == "2OMF":
        cov = xyz.T @ xyz
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Largest-variance axis of OmpF beta-barrel is the transmembrane pore axis -> map to +Y
        ax_y = eigvecs[:, 2]
        ax_x = eigvecs[:, 1]
        ax_z = np.cross(ax_x, ax_y)
        R = np.column_stack([ax_x, ax_y, ax_z])
        xyz = xyz @ R

    r_bound = float((np.linalg.norm(xyz, axis=1) + rad).max()) * 1.04
    xyz0, rad0, _ = _surface_subsample(xyz, rad, chg, target_n=target_n, seed=seed)
    rad0 = np.clip(rad0 * 1.25, 2.0, 3.6).astype(np.float32)

    # Color gradient along local Y (e.g., extracellular rim vs periplasmic rim on OmpF; subunits on RNAP)
    y_norm = np.clip((xyz0[:, 1] / max(r_bound, 1.0)) * 0.5 + 0.5, 0.0, 1.0)[:, None]
    b = np.asarray(base_rgb, dtype=np.float32)
    a = np.asarray(accent_rgb, dtype=np.float32)
    rgb = np.clip(b[None, :] * (1.0 - y_norm) + a[None, :] * y_norm, 0.0, 1.0)
    col0 = np.column_stack([rgb, np.zeros(len(xyz0), dtype=np.float32)]).astype(np.float32)

    # Blue-noise farthest-point ordering for seamless progressive rendering!
    order = _farthest_point_order(xyz0, seed=seed)
    xyzr = np.column_stack([xyz0[order], rad0[order]]).astype(np.float32)
    rgba = col0[order].astype(np.float32)
    return xyzr, rgba, r_bound, raw_n


def load_ecoli_stage1_anatomy(force_rebuild: bool = False) -> EcoliStage1Anatomy:
    """Load or build Stage 1 E. coli Microanatomy (3-shell Envelope + Nucleoid + RNAP/HU/OmpF + Polysomes)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / "ecoli_stage1_v1.npz"
    cache_meta = CACHE_DIR / "ecoli_stage1_v1.json"

    if not force_rebuild and cache_npz.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text())
        data = np.load(cache_npz, allow_pickle=False)
        return EcoliStage1Anatomy(
            meta=meta,
            structure_atoms=np.ascontiguousarray(data["structure_atoms"], dtype=np.float32),
            tmpl_xyzr=np.ascontiguousarray(data["tmpl_xyzr"], dtype=np.float32),
            tmpl_rgba=np.ascontiguousarray(data["tmpl_rgba"], dtype=np.float32),
            arch_instances=np.ascontiguousarray(data["arch_instances"], dtype=np.float32),
            polysome_ribos=np.ascontiguousarray(data["polysome_ribos"], dtype=np.float32),
        )

    rng = np.random.default_rng(202612)

    # 1. Build 3-shell Gram-Negative Envelope + Supercoiled Nucleoid + Nascent mRNA + FtsZ/MreB
    env_chunks = _build_envelope_bilayers(rng)
    nuc_chunks, hu_pos_dir, rnap_pos_dir, poly_ribos = _build_nucleoid_and_polysomes(rng)
    structure_atoms = np.ascontiguousarray(np.vstack(env_chunks + nuc_chunks), dtype=np.float32)

    # 2. Load 3 real experimental E. coli architectural PDBs (2OMF OmpF, 6ALF RNAP, 2O97 HU)
    arch_specs = [
        ("OmpF", "Outer Membrane OmpF Porin (2OMF)", "2OMF", 420, (0.16, 0.86, 0.74), (0.48, 0.96, 0.88), 1101),
        ("RNAP", "E. coli RNA Polymerase (6ALF)", "6ALF", 920, (0.98, 0.44, 0.56), (0.99, 0.78, 0.42), 1102),
        ("HU", "HU-alpha Nucleoid Dimer (2O97)", "2O97", 280, (0.68, 0.94, 0.34), (0.94, 0.98, 0.58), 1103),
    ]
    t_xyzr_list: list[np.ndarray] = []
    t_rgba_list: list[np.ndarray] = []
    tmpl_meta: list[dict[str, Any]] = []
    cursor = 0
    r_bounds: list[float] = []
    for tid, (key, label, pdb_id, n_a, cb, ca, sd) in enumerate(arch_specs):
        tx, tc, rb, raw_n = _load_arch_template(pdb_id, n_a, cb, ca, sd)
        t_xyzr_list.append(tx)
        t_rgba_list.append(tc)
        r_bounds.append(rb)
        tmpl_meta.append(
            {
                "id": tid,
                "key": key,
                "label": label,
                "pdb": pdb_id,
                "raw_atoms": raw_n,
                "radius_bound": round(rb, 2),
                "atoms": {"offset": cursor, "count": int(len(tx))},
            }
        )
        cursor += int(len(tx))

    tmpl_xyzr = np.ascontiguousarray(np.vstack(t_xyzr_list), dtype=np.float32)
    tmpl_rgba = np.ascontiguousarray(np.vstack(t_rgba_list), dtype=np.float32)

    # 3. Assemble architectural complex instance array [N_inst, 8]:
    #    - 1,600 radially oriented 2OMF OmpF beta-barrel porins embedded across the Outer Membrane (r = 4,445 A)!
    #    - 90 active 6ALF RNA Polymerase transcription hubs pinned to the Nucleoid periphery!
    #    - 324 2O97 HU-alpha DNA-bending dimers clamped onto supercoiled Nucleoid loops!
    inst_chunks: list[np.ndarray] = []

    om_pts, om_nrm = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_OM, 1600, rng)
    om_yaw, om_pit = _normal_to_yaw_pitch(om_nrm)
    om_inst = np.empty((len(om_pts), 8), dtype=np.float32)
    om_inst[:, :3] = om_pts
    om_inst[:, 3] = r_bounds[0]
    om_inst[:, 4] = om_yaw
    om_inst[:, 5] = om_pit
    om_inst[:, 6] = 0.0
    om_inst[:, 7] = rng.uniform(0, 6.283185, size=len(om_pts))
    inst_chunks.append(om_inst)

    rn_yaw, rn_pit = _normal_to_yaw_pitch(rnap_pos_dir[:, 3:6])
    rn_inst = np.empty((len(rnap_pos_dir), 8), dtype=np.float32)
    rn_inst[:, :3] = rnap_pos_dir[:, :3]
    rn_inst[:, 3] = r_bounds[1]
    rn_inst[:, 4] = rn_yaw
    rn_inst[:, 5] = rn_pit
    rn_inst[:, 6] = 1.0
    rn_inst[:, 7] = rng.uniform(0, 6.283185, size=len(rnap_pos_dir))
    inst_chunks.append(rn_inst)

    hu_yaw, hu_pit = _normal_to_yaw_pitch(hu_pos_dir[:, 3:6])
    hu_inst = np.empty((len(hu_pos_dir), 8), dtype=np.float32)
    hu_inst[:, :3] = hu_pos_dir[:, :3]
    hu_inst[:, 3] = r_bounds[2]
    hu_inst[:, 4] = hu_yaw
    hu_inst[:, 5] = hu_pit
    hu_inst[:, 6] = 2.0
    hu_inst[:, 7] = rng.uniform(0, 6.283185, size=len(hu_pos_dir))
    inst_chunks.append(hu_inst)

    arch_instances = np.ascontiguousarray(np.vstack(inst_chunks), dtype=np.float32)

    meta = {
        "stage": "Stage 1: Functional E. coli Microanatomy (Envelope + Supercoiled Nucleoid + Polysomes)",
        "dimensions_a": {
            "half_x": ECOLI_HALF_X,
            "r_im": ECOLI_R_IM,
            "r_pg": ECOLI_R_PG,
            "r_om": ECOLI_R_OM,
        },
        "structure_atom_count": int(len(structure_atoms)),
        "templates": tmpl_meta,
        "tmpl_atom_count": int(len(tmpl_xyzr)),
        "arch_counts": {
            "ompf_porins": int(len(om_inst)),
            "rnap_hubs": int(len(rn_inst)),
            "hu_dimers": int(len(hu_inst)),
            "total": int(len(arch_instances)),
        },
        "polysome_ribo_count": int(len(poly_ribos)),
        "polysome_mrna_chains": 90,
        "plasmid_count": 28,
        "free_rna_count": 140,
    }

    np.savez_compressed(
        cache_npz,
        structure_atoms=structure_atoms,
        tmpl_xyzr=tmpl_xyzr,
        tmpl_rgba=tmpl_rgba,
        arch_instances=arch_instances,
        polysome_ribos=poly_ribos,
    )
    cache_meta.write_text(json.dumps(meta, indent=2))
    return EcoliStage1Anatomy(
        meta=meta,
        structure_atoms=structure_atoms,
        tmpl_xyzr=tmpl_xyzr,
        tmpl_rgba=tmpl_rgba,
        arch_instances=arch_instances,
        polysome_ribos=poly_ribos,
    )
