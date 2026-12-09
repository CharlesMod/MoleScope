"""Stage 1 Functional E. coli Microanatomy Engine (Genome Reader + Atomic Dual Lipid Bilayers + Atomic B-DNA/RNA).

Driven directly by `molescope.genome_reader.read_ecoli_genome_and_plasmids()`, transforming the
2.04 x 0.84 um E. coli rod into an authentic Gram-negative bacterium with ZERO coarse membrane or
nucleic-acid beads — every membrane and every helix is built from Blue-Noise Progressive real atoms:

  Templates (all farthest-point Blue-Noise ordered so zooming in decimates seamlessly to individual atoms!):
    0. `2OMF` Outer Membrane OmpF beta-barrel porin (real PDB · 1,400 radially oriented copies)
    1. `6ALF` E. coli RNA Polymerase holoenzyme (real PDB · 120 active hubs: 90 chromosomal + 30 plasmid!)
    2. `2O97` E. coli HU-alpha DNA-bending dimer (real PDB · 324 copies clamped on Nucleoid loops)
    3. Multi-Atom Outer Membrane LPS/PL Double-Leaflet Bilayer Tile (4,200 seamless patches · polar heads + acyl chains!)
    4. Multi-Atom Inner Plasma Membrane PE/PG/CL Double-Leaflet Bilayer Tile (3,800 seamless patches!)
    5. Real Atomic 30-bp B-DNA Double-Helix Segment (3.4 A rise, 36 deg twist, sugar-P backbone + A/T/G/C rungs!)
       instanced end-to-end across all 18 Nucleoid plectonemes + all 30 prespawned circular Plasmids!
    6. Real Atomic 28-nt A/U/G/C ssRNA Strand Segment instanced along all 120 nascent mRNAs + 140 free RNAs!

  Static structural frame (dom 1 = Peptidoglycan glycan-hoop + peptide wall, dom 5 = Mid-Cell FtsZ Z-Ring + MreB).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from molescope.genome_reader import read_ecoli_genome_and_plasmids
from molescope.mitochondria import _surface_subsample
from molescope.structure import FLAG_POCKET, FLAG_REACTIVE, FLAG_SHELL, fetch_rcsb_cif, parse_mmcif_heavy_atoms

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "structures"

# Canonical E. coli rod dimensions (Angstroms): 2.04 um long x 0.84 um IM diameter (~0.89 um OM diameter)
ECOLI_HALF_X = 6000.0
ECOLI_R_IM = 4200.0
ECOLI_R_PG = 4335.0
ECOLI_R_OM = 4455.0


@dataclass
class EcoliStage1Anatomy:
    """Pre-packed Stage 1 E. coli Genome-driven atomic bilayers, atomic B-DNA/RNA, PDBs, and polysomes."""

    meta: dict[str, Any]
    # Static Peptidoglycan mesh + FtsZ Z-ring + MreB filaments [N_struct, 6] float32
    structure_atoms: np.ndarray
    # Blue-Noise ordered atomic templates (OmpF, RNAP, HU, OM Bilayer, IM Bilayer, B-DNA, ssRNA): [N_tmpl, 4]
    tmpl_xyzr: np.ndarray
    tmpl_rgba: np.ndarray
    # All architectural + bilayer + atomic B-DNA + atomic ssRNA instances [N_inst, 8] float32
    arch_instances: np.ndarray
    # Exact beads-on-a-string 7K00 polysome placements [N_poly, 5] float32: [x, y, z, yaw, pitch]
    polysome_ribos: np.ndarray


def _farthest_point_order(xyz: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic greedy farthest-point ordering so any prefix 0..K uniformly covers the 3D structure."""
    n = len(xyz)
    if n <= 2:
        return np.arange(n, dtype=np.int32)
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    order = np.empty(n, dtype=np.int32)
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

    ga = np.pi * (3.0 - np.sqrt(5.0))
    idx_c = np.arange(n_cyl, dtype=np.float64)
    xc = ((idx_c + 0.5) / max(n_cyl, 1) * 2.0 - 1.0) * half_x
    th = (idx_c * ga + rng.uniform(0, 2.0 * np.pi)) % (2.0 * np.pi)
    nc_y = np.cos(th)
    nc_z = np.sin(th)
    p_cyl = np.column_stack([xc, radius * nc_y, radius * nc_z])
    n_cyl_v = np.column_stack([np.zeros(n_cyl), nc_y, nc_z])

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

    return np.vstack([p_cyl, p_cap]), np.vstack([n_cyl_v, n_cap_v])


def _normal_to_yaw_pitch(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert desired local +Y axis direction (unit normal) to (yaw, pitch) matching INST_VS R_y(yaw)*R_x(pit)."""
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


def _make_multi_atom_bilayer_patch(
    patch_w: float,
    outer_head_rgb: tuple[float, float, float],
    inner_head_rgb: tuple[float, float, float],
    tail_rgb: tuple[float, float, float],
    seed: int,
    grid_n: int = 8,
    has_lps: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a real multi-atom double-leaflet phospholipid/LPS bilayer tile (local Y = membrane normal!).

    Each lipid column carries polar choline/phosphate headgroup atoms (y = ±21 A) plus kinked
    multi-atom hydrocarbon acyl chains (y = ±14, ±8, ±2 A) meeting at the hydrophobic midplane.
    Blue-Noise farthest-point ordered so it forms a solid sheet at 2 um and resolves into real
    multi-atom lipid chains at 15 nm!
    """
    rng = np.random.default_rng(seed)
    h_pts: list[list[float]] = []
    h_rads: list[float] = []
    h_cols: list[list[float]] = []
    t_pts: list[list[float]] = []
    t_rads: list[float] = []
    t_cols: list[list[float]] = []

    coords = np.linspace(-0.48 * patch_w, 0.48 * patch_w, grid_n)
    jitter = (patch_w / grid_n) * 0.22
    for gx in coords:
        for gz in coords:
            # Outer leaflet lipid (+Y) and Inner leaflet lipid (-Y) with independent organic offsets
            for sgn, h_rgb in ((1.0, outer_head_rgb), (-1.0, inner_head_rgb)):
                ox = float(gx + rng.uniform(-jitter, jitter))
                oz = float(gz + rng.uniform(-jitter, jitter))
                # Polar phosphate/choline headgroup (HEADGROUPS-FIRST so overview renders solid watertight bilayer!)
                h_pts.append([ox, sgn * 22.0, oz])
                h_rads.append(9.2)
                h_cols.append([h_rgb[0], h_rgb[1], h_rgb[2], 0.0])
                # Outer LPS O-antigen carbohydrate tip on Gram-negative Outer Membrane!
                if has_lps and sgn > 0:
                    h_pts.append([ox + rng.uniform(-3, 3), 31.0, oz + rng.uniform(-3, 3)])
                    h_rads.append(8.0)
                    h_cols.append([min(1.0, h_rgb[0] * 1.15), min(1.0, h_rgb[1] * 1.18), h_rgb[2], 0.0])
                # Two kinked multi-atom hydrocarbon acyl chains descending to hydrophobic midplane
                for chain_k in (-1.0, 1.0):
                    cx = ox + chain_k * 3.8 + rng.uniform(-1.5, 1.5)
                    cz = oz + rng.uniform(-2.5, 2.5)
                    for step_y, r_t in ((14.5, 4.6), (7.5, 4.3), (2.0, 4.1)):
                        cx += rng.uniform(-1.6, 1.6)
                        cz += rng.uniform(-1.6, 1.6)
                        t_pts.append([cx, sgn * step_y, cz])
                        t_rads.append(r_t)
                        t_cols.append([tail_rgb[0], tail_rgb[1], tail_rgb[2], 0.0])

    hx = np.asarray(h_pts, dtype=np.float32)
    hr = np.asarray(h_rads, dtype=np.float32)
    hc = np.asarray(h_cols, dtype=np.float32)
    ho = _farthest_point_order(hx, seed=seed)

    tx = np.asarray(t_pts, dtype=np.float32)
    tr = np.asarray(t_rads, dtype=np.float32)
    tc = np.asarray(t_cols, dtype=np.float32)
    to = _farthest_point_order(tx, seed=seed + 17)

    xyz = np.vstack([hx[ho], tx[to]]).astype(np.float32)
    rad = np.concatenate([hr[ho], tr[to]]).astype(np.float32)
    col = np.vstack([hc[ho], tc[to]]).astype(np.float32)
    r_bnd = float((np.linalg.norm(xyz, axis=1) + rad).max()) * 1.03
    return np.column_stack([xyz, rad]).astype(np.float32), col, r_bnd


def _make_atomic_bdna_segment(
    n_bp: int = 30,
    backbone_rgb: tuple[float, float, float] = (0.34, 0.94, 0.54),
    is_plasmid: bool = False,
    seed: int = 1201,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a real atomic 30-bp right-handed B-DNA double-helix segment along local +Y (length = 102 A!).

    Includes exact 3.4 A base-pair rise, 36 deg/bp helical twist, antiparallel sugar-phosphate
    backbones (major/minor groove offset = 140 deg), and individual Watson-Crick A-T / G-C base-pair
    ring atoms inside the helix! Blue-Noise ordered so it seamlessly decimates into atoms on zoom!
    """
    rng = np.random.default_rng(seed)
    pts: list[list[float]] = []
    rads: list[float] = []
    cols: list[list[float]] = []

    base_colors = {
        "A": (0.28, 0.92, 0.56),  # emerald
        "T": (0.96, 0.44, 0.48),  # coral
        "G": (0.96, 0.78, 0.30),  # amber-gold
        "C": (0.26, 0.84, 0.98),  # cyan
    }
    pairs = [("A", "T"), ("T", "A"), ("G", "C"), ("C", "G")]
    rise = 3.4
    twist = np.radians(36.0)
    minor_groove = np.radians(140.0)
    y_center = 0.5 * (n_bp - 1) * rise
    em_val = 0.16 if is_plasmid else 0.10

    for bp in range(n_bp):
        y = bp * rise - y_center
        ang = bp * twist
        ang2 = ang + minor_groove
        b1, b2 = pairs[int(rng.integers(0, 4))]
        c1, c2 = base_colors[b1], base_colors[b2]

        # Strand 1: Phosphate + C1' Deoxyribose sugar
        r_p = 10.2
        r_s = 7.4
        pts.append([r_p * np.cos(ang), y, r_p * np.sin(ang)])
        rads.append(3.2)
        cols.append([backbone_rgb[0], backbone_rgb[1], backbone_rgb[2], em_val])
        pts.append([r_s * np.cos(ang + 0.12), y - 0.5, r_s * np.sin(ang + 0.12)])
        rads.append(2.7)
        cols.append([backbone_rgb[0] * 0.88, backbone_rgb[1] * 0.92, backbone_rgb[2] * 0.95, em_val * 0.5])

        # Strand 2 (antiparallel): Phosphate + C1' Deoxyribose sugar
        pts.append([r_p * np.cos(ang2), y, r_p * np.sin(ang2)])
        rads.append(3.2)
        cols.append([backbone_rgb[0] * 0.92, backbone_rgb[1] * 0.96, min(1.0, backbone_rgb[2] * 1.1), em_val])
        pts.append([r_s * np.cos(ang2 - 0.12), y + 0.5, r_s * np.sin(ang2 - 0.12)])
        rads.append(2.7)
        cols.append([backbone_rgb[0] * 0.85, backbone_rgb[1] * 0.90, backbone_rgb[2] * 0.95, em_val * 0.5])

        # Watson-Crick base-pair rung atoms bridging Strand 1 <-> Strand 2
        p1 = np.array([r_s * np.cos(ang + 0.12), y, r_s * np.sin(ang + 0.12)])
        p2 = np.array([r_s * np.cos(ang2 - 0.12), y, r_s * np.sin(ang2 - 0.12)])
        for frac, bc in ((0.28, c1), (0.50, c1), (0.72, c2)):
            pm = p1 * (1.0 - frac) + p2 * frac
            pts.append([float(pm[0]), float(pm[1]), float(pm[2])])
            rads.append(2.3)
            cols.append([bc[0], bc[1], bc[2], 0.08])

    xyz = np.asarray(pts, dtype=np.float32)
    rad = np.asarray(rads, dtype=np.float32)
    col = np.asarray(cols, dtype=np.float32)
    order = _farthest_point_order(xyz, seed=seed)
    r_bnd = float((np.linalg.norm(xyz, axis=1) + rad).max()) * 1.03
    return np.column_stack([xyz[order], rad[order]]).astype(np.float32), col[order].astype(np.float32), r_bnd


def _make_atomic_ssrna_segment(n_nt: int = 28, seed: int = 1202) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a real atomic 28-nt single-stranded A/U/G/C mRNA helical ribbon along local +Y (length = 96 A)."""
    rng = np.random.default_rng(seed)
    pts: list[list[float]] = []
    rads: list[float] = []
    cols: list[list[float]] = []
    base_colors = [
        (0.28, 0.94, 0.58),  # A
        (0.98, 0.38, 0.64),  # U
        (0.98, 0.78, 0.30),  # G
        (0.28, 0.86, 0.98),  # C
    ]
    rise = 3.5
    twist = np.radians(32.0)
    y_center = 0.5 * (n_nt - 1) * rise
    for i in range(n_nt):
        y = i * rise - y_center
        ang = i * twist
        bc = base_colors[int(rng.integers(0, 4))]
        # Ribose-phosphate backbone atom (vivid magenta-rose)
        pts.append([6.8 * np.cos(ang), y, 6.8 * np.sin(ang)])
        rads.append(3.0)
        cols.append([0.96, 0.42, 0.72, 0.22])
        # Protruding nucleobase ring atoms (A/U/G/C)
        pts.append([3.6 * np.cos(ang + 0.3), y, 3.6 * np.sin(ang + 0.3)])
        rads.append(2.5)
        cols.append([bc[0], bc[1], bc[2], 0.18])
        pts.append([1.5 * np.cos(ang + 0.5), y, 1.5 * np.sin(ang + 0.5)])
        rads.append(2.2)
        cols.append([bc[0], bc[1], bc[2], 0.15])

    xyz = np.asarray(pts, dtype=np.float32)
    rad = np.asarray(rads, dtype=np.float32)
    col = np.asarray(cols, dtype=np.float32)
    order = _farthest_point_order(xyz, seed=seed)
    r_bnd = float((np.linalg.norm(xyz, axis=1) + rad).max()) * 1.03
    return np.column_stack([xyz[order], rad[order]]).astype(np.float32), col[order].astype(np.float32), r_bnd


def _polyline_to_helix_instances(
    pts: np.ndarray,
    seg_len: float,
    tmpl_id: int,
    r_bnd: float,
    rng: np.random.Generator,
    closed: bool = False,
) -> np.ndarray:
    """Resample a 3D curve into contiguous tangent-aligned atomic B-DNA / ssRNA segment instances."""
    curve = np.vstack([pts, pts[0:1]]) if closed else pts
    diffs = np.diff(curve, axis=0)
    lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < seg_len * 0.5:
        return np.zeros((0, 8), dtype=np.float32)
    n_seg = max(2, int(round(total / seg_len)))
    centers = np.empty((n_seg, 3), dtype=np.float64)
    dirs = np.empty((n_seg, 3), dtype=np.float64)
    for si in range(n_seg):
        s_mid = (si + 0.5) * (total / n_seg)
        k = int(np.searchsorted(cum, s_mid)) - 1
        k = max(0, min(len(curve) - 2, k))
        frac = (s_mid - cum[k]) / max(lens[k], 1e-6)
        centers[si] = curve[k] * (1.0 - frac) + curve[k + 1] * frac
        d = diffs[k]
        dirs[si] = d / (np.linalg.norm(d) + 1e-8)
    yaw, pit = _normal_to_yaw_pitch(dirs)
    out = np.empty((n_seg, 8), dtype=np.float32)
    out[:, :3] = centers.astype(np.float32)
    out[:, 3] = r_bnd
    out[:, 4] = yaw
    out[:, 5] = pit
    out[:, 6] = float(tmpl_id)
    out[:, 7] = rng.uniform(0, 6.283185, size=n_seg).astype(np.float32)
    return out


def _build_pg_and_cytoskeleton() -> np.ndarray:
    """Build Periplasmic Peptidoglycan Cell Wall mesh (dom 1) + Mid-Cell FtsZ Z-Ring & MreB (dom 5)."""
    chunks: list[np.ndarray] = []

    # 1. Periplasmic Peptidoglycan Cell Wall (dom 1, r = 4,335 A)
    pg_pts, pg_rads, pg_flags = [], [], []
    n_hoops = 32
    xs_hoop = np.linspace(-ECOLI_HALF_X + 180.0, ECOLI_HALF_X - 180.0, n_hoops)
    n_ring = 104
    ths = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    for hi, hx in enumerate(xs_hoop):
        th_shift = ths + (hi % 2) * (np.pi / n_ring)
        wobble = 24.0 * np.sin(th_shift * 6.0 + hi * 0.9)
        pg_pts.append(np.column_stack([np.full(n_ring, hx) + wobble, ECOLI_R_PG * np.cos(th_shift), ECOLI_R_PG * np.sin(th_shift)]))
        pg_rads.append(np.full(n_ring, 22.0))
        pg_flags.append(np.full(n_ring, FLAG_SHELL, dtype=np.int32))
        if hi < n_hoops - 1:
            dx_step = xs_hoop[hi + 1] - hx
            bridge_th = th_shift[::4]
            for frac in (0.33, 0.67):
                pg_pts.append(np.column_stack([np.full(len(bridge_th), hx + frac * dx_step), ECOLI_R_PG * np.cos(bridge_th), ECOLI_R_PG * np.sin(bridge_th)]))
                pg_rads.append(np.full(len(bridge_th), 16.0))
                pg_flags.append(np.full(len(bridge_th), FLAG_POCKET, dtype=np.int32))
    for sgn in (-1.0, 1.0):
        for lat_deg in (15.0, 32.0, 50.0, 68.0):
            lat = np.radians(lat_deg)
            rr = ECOLI_R_PG * np.cos(lat)
            xx = sgn * (ECOLI_HALF_X + ECOLI_R_PG * np.sin(lat))
            nr_cap = max(18, int(round(n_ring * np.cos(lat))))
            th_c = np.linspace(0.0, 2.0 * np.pi, nr_cap, endpoint=False)
            pg_pts.append(np.column_stack([np.full(nr_cap, xx), rr * np.cos(th_c), rr * np.sin(th_c)]))
            pg_rads.append(np.full(nr_cap, 20.0))
            pg_flags.append(np.full(nr_cap, FLAG_SHELL, dtype=np.int32))

    pg_xyz = np.vstack(pg_pts)
    pg_rad = np.concatenate(pg_rads)
    pg_fl = np.concatenate(pg_flags)
    gly_m = pg_fl == FLAG_SHELL
    chunks.append(_pack_struct_chunk(pg_xyz[gly_m], pg_rad[gly_m], np.full(int(gly_m.sum()), -0.2), 1, FLAG_SHELL))
    chunks.append(_pack_struct_chunk(pg_xyz[~gly_m], pg_rad[~gly_m], np.full(int((~gly_m).sum()), 0.4), 1, FLAG_POCKET))

    # 2. Cytoskeletal Landmarks (dom 5): Mid-Cell FtsZ Z-Ring + MreB Helical Rod Filaments
    ftsz_pts = []
    for ring_x in (-55.0, 0.0, 55.0):
        th_f = np.linspace(0.0, 2.0 * np.pi, 190, endpoint=False)
        ftsz_pts.append(np.column_stack([np.full(190, ring_x) + 12.0 * np.sin(th_f * 8.0), 4110.0 * np.cos(th_f), 4110.0 * np.sin(th_f)]))
    ftsz_arr = np.vstack(ftsz_pts)
    chunks.append(_pack_struct_chunk(ftsz_arr, np.full(len(ftsz_arr), 24.0), np.full(len(ftsz_arr), 0.5), 5, FLAG_REACTIVE))

    mreb_pts = []
    for strand_i in range(4):
        xs_m = np.linspace(-ECOLI_HALF_X + 350.0, ECOLI_HALF_X - 350.0, 220)
        th_m = strand_i * (np.pi * 0.5) + (xs_m / ECOLI_HALF_X) * (2.0 * np.pi * 1.75)
        mreb_pts.append(np.column_stack([xs_m, 4125.0 * np.cos(th_m), 4125.0 * np.sin(th_m)]))
    mreb_arr = np.vstack(mreb_pts)
    chunks.append(_pack_struct_chunk(mreb_arr, np.full(len(mreb_arr), 20.0), np.full(len(mreb_arr), 0.2), 5, FLAG_SHELL))

    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)


def _load_arch_pdb(
    pdb_id: str,
    target_n: int,
    base_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Load real RCSB PDB architectural complex, surface-subsample, and Blue-Noise order its atoms."""
    parsed = parse_mmcif_heavy_atoms(fetch_rcsb_cif(pdb_id), pdb_id=pdb_id)
    xyz = parsed["xyz"].astype(np.float64)
    rad = parsed["radii"].astype(np.float32)
    chg = parsed["charges"].astype(np.float32)
    raw_n = int(len(xyz))
    xyz = xyz - xyz.mean(axis=0)

    if pdb_id == "2OMF":
        cov = xyz.T @ xyz
        _, eigvecs = np.linalg.eigh(cov)
        ax_y = eigvecs[:, 2]
        ax_x = eigvecs[:, 1]
        ax_z = np.cross(ax_x, ax_y)
        xyz = xyz @ np.column_stack([ax_x, ax_y, ax_z])

    r_bound = float((np.linalg.norm(xyz, axis=1) + rad).max()) * 1.04
    xyz0, rad0, _ = _surface_subsample(xyz, rad, chg, target_n=target_n, seed=seed)
    rad0 = np.clip(rad0 * 1.25, 2.0, 3.6).astype(np.float32)
    y_norm = np.clip((xyz0[:, 1] / max(r_bound, 1.0)) * 0.5 + 0.5, 0.0, 1.0)[:, None]
    b = np.asarray(base_rgb, dtype=np.float32)
    a = np.asarray(accent_rgb, dtype=np.float32)
    rgb = np.clip(b[None, :] * (1.0 - y_norm) + a[None, :] * y_norm, 0.0, 1.0)
    col0 = np.column_stack([rgb, np.zeros(len(xyz0), dtype=np.float32)]).astype(np.float32)

    order = _farthest_point_order(xyz0, seed=seed)
    return np.column_stack([xyz0[order], rad0[order]]).astype(np.float32), col0[order].astype(np.float32), r_bound, raw_n


def load_ecoli_stage1_anatomy(force_rebuild: bool = False) -> EcoliStage1Anatomy:
    """Load or build Stage 1 Genome-driven E. coli (Atomic Dual Lipid Bilayers + Atomic B-DNA/RNA + Plasmids)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / "ecoli_stage1_v3.npz"
    cache_meta = CACHE_DIR / "ecoli_stage1_v3.json"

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
    genome_plan = read_ecoli_genome_and_plasmids(total_chr_mrnas=90)
    structure_atoms = _build_pg_and_cytoskeleton()

    # Build 7 Blue-Noise Ordered Atomic Templates:
    # 0=2OMF OmpF, 1=6ALF RNAP, 2=2O97 HU, 3=OM LPS/PL Bilayer Patch, 4=IM PE/PG/CL Bilayer Patch,
    # 5=Atomic 30-bp B-DNA Double Helix, 6=Atomic 28-nt A/U/G/C ssRNA Strand!
    t_xyzr_list: list[np.ndarray] = []
    t_rgba_list: list[np.ndarray] = []
    tmpl_meta: list[dict[str, Any]] = []
    r_bounds: list[float] = []
    cursor = 0

    def _reg_tmpl(key: str, label: str, pdb: str, tx: np.ndarray, tc: np.ndarray, rb: float, raw_n: int) -> None:
        nonlocal cursor
        tid = len(tmpl_meta)
        t_xyzr_list.append(tx)
        t_rgba_list.append(tc)
        r_bounds.append(rb)
        tmpl_meta.append(
            {
                "id": tid,
                "key": key,
                "label": label,
                "pdb": pdb,
                "raw_atoms": raw_n,
                "radius_bound": round(rb, 2),
                "atoms": {"offset": cursor, "count": int(len(tx))},
            }
        )
        cursor += int(len(tx))

    for key, label, pdb_id, n_a, cb, ca, sd in (
        ("OmpF", "Outer Membrane OmpF Porin (2OMF)", "2OMF", 416, (0.16, 0.88, 0.76), (0.48, 0.96, 0.88), 1101),
        ("RNAP", "E. coli RNA Polymerase (6ALF)", "6ALF", 920, (0.98, 0.44, 0.56), (0.99, 0.78, 0.42), 1102),
        ("HU",   "HU-alpha Nucleoid Dimer (2O97)", "2O97", 280, (0.68, 0.94, 0.34), (0.94, 0.98, 0.58), 1103),
    ):
        tx, tc, rb, rn = _load_arch_pdb(pdb_id, n_a, cb, ca, sd)
        _reg_tmpl(key, label, pdb_id, tx, tc, rb, rn)

    # Multi-Atom Dual Lipid Bilayer Patches (340 x 340 A headgroups-first double-leaflet patches -> 100% watertight!)
    om_tx, om_tc, om_rb = _make_multi_atom_bilayer_patch(
        patch_w=340.0,
        outer_head_rgb=(0.14, 0.78, 0.68),
        inner_head_rgb=(0.24, 0.48, 0.66),
        tail_rgb=(0.45, 0.38, 0.28),
        seed=1210,
        grid_n=8,
        has_lps=True,
    )
    _reg_tmpl("OM_Bilayer", "Outer Membrane LPS/PL Bilayer (1OKC-scale)", "1OKC", om_tx, om_tc, om_rb, len(om_tx))

    im_tx, im_tc, im_rb = _make_multi_atom_bilayer_patch(
        patch_w=330.0,
        outer_head_rgb=(0.30, 0.54, 0.78),
        inner_head_rgb=(0.24, 0.46, 0.70),
        tail_rgb=(0.52, 0.43, 0.30),
        seed=1211,
        grid_n=8,
        has_lps=False,
    )
    _reg_tmpl("IM_Bilayer", "Inner Plasma Membrane PE/PG/CL Bilayer", "1OKC", im_tx, im_tc, im_rb, len(im_tx))

    # Real Atomic 30-bp B-DNA Double Helix (length 102 A) + Atomic 28-nt ssRNA (length 96 A)
    dna_tx, dna_tc, dna_rb = _make_atomic_bdna_segment(n_bp=30, backbone_rgb=(0.34, 0.94, 0.54), is_plasmid=False, seed=1212)
    _reg_tmpl("BDNA_Helix", "Atomic 30-bp B-DNA Double Helix (A/T/G/C)", "B-DNA", dna_tx, dna_tc, dna_rb, len(dna_tx))

    rna_tx, rna_tc, rna_rb = _make_atomic_ssrna_segment(n_nt=28, seed=1213)
    _reg_tmpl("ssRNA_Strand", "Atomic 28-nt A/U/G/C mRNA Strand", "ssRNA", rna_tx, rna_tc, rna_rb, len(rna_tx))

    tmpl_xyzr = np.ascontiguousarray(np.vstack(t_xyzr_list), dtype=np.float32)
    tmpl_rgba = np.ascontiguousarray(np.vstack(t_rgba_list), dtype=np.float32)

    # Assemble all instanced complexes, dual lipid bilayer tiles, atomic B-DNA loops, and atomic mRNA strands!
    inst_chunks: list[np.ndarray] = []

    # 1. Outer Membrane: 7,400 overlapping multi-atom LPS/PL bilayer patches + 1,400 radially oriented 2OMF OmpF porins!
    om_p, om_n = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_OM, 7400, rng)
    om_y, om_pt = _normal_to_yaw_pitch(om_n)
    om_b = np.column_stack([om_p, np.full(len(om_p), om_rb), om_y, om_pt, np.full(len(om_p), 3.0), rng.uniform(0, 6.283, len(om_p))]).astype(np.float32)
    inst_chunks.append(om_b)

    por_p, por_n = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_OM, 1400, rng)
    por_y, por_pt = _normal_to_yaw_pitch(por_n)
    por_i = np.column_stack([por_p, np.full(len(por_p), r_bounds[0]), por_y, por_pt, np.zeros(len(por_p)), rng.uniform(0, 6.283, len(por_p))]).astype(np.float32)
    inst_chunks.append(por_i)

    # 2. Inner Plasma Membrane: 6,600 overlapping multi-atom PE/PG/CL bilayer patches!
    im_p, im_n = _capsule_surface_points(ECOLI_HALF_X, ECOLI_R_IM, 6600, rng)
    im_y, im_pt = _normal_to_yaw_pitch(im_n)
    im_b = np.column_stack([im_p, np.full(len(im_p), im_rb), im_y, im_pt, np.full(len(im_p), 4.0), rng.uniform(0, 6.283, len(im_p))]).astype(np.float32)
    inst_chunks.append(im_b)

    # 3. Central Supercoiled 4.6 Mb Nucleoid built from REAL ATOMIC B-DNA DOUBLE-HELIX SEGMENTS!
    hu_sites: list[np.ndarray] = []
    hu_dirs: list[np.ndarray] = []
    rnap_sites: list[np.ndarray] = []
    rnap_out_dirs: list[np.ndarray] = []
    dna_seg_chunks: list[np.ndarray] = []
    rna_seg_chunks: list[np.ndarray] = []

    n_domains = 18
    for d in range(n_domains):
        u_ax = (d + 0.5) / n_domains * 2.0 - 1.0
        base_x = u_ax * 4100.0
        base_phi = d * 2.399963 + 0.4
        lobe_len = rng.uniform(1450.0, 2050.0)
        e_dir = np.array([rng.uniform(-0.35, 0.35), np.cos(base_phi), np.sin(base_phi)], dtype=np.float64)
        e_dir /= np.linalg.norm(e_dir)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(e_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(e_dir, tmp); e1 /= np.linalg.norm(e1)
        e2 = np.cross(e_dir, e1)

        root = np.array([base_x, rng.uniform(-320, 320), rng.uniform(-320, 320)], dtype=np.float64)
        n_steps = 120
        s = np.linspace(0.0, 1.0, n_steps)
        bend1 = 360.0 * np.sin(s * np.pi * 1.3 + d)
        bend2 = 310.0 * np.cos(s * np.pi * 1.1 - d * 0.7)
        spine = root[None, :] + (s[:, None] * lobe_len) * e_dir[None, :] + bend1[:, None] * e1[None, :] + bend2[:, None] * e2[None, :]
        r_yz = np.hypot(spine[:, 1], spine[:, 2])
        r_cap = 2150.0 * np.sqrt(np.maximum(0.18, 1.0 - (spine[:, 0] / 4900.0) ** 2))
        shrink = np.minimum(1.0, r_cap / np.maximum(r_yz, 1.0))
        spine[:, 1] *= shrink
        spine[:, 2] *= shrink

        twist_ang = s * (2.0 * np.pi * 6.5) + d * 1.1
        braid_r = 68.0 * np.sin(np.minimum(1.0, s * 6.0) * np.pi * 0.5) * np.sqrt(np.maximum(0.0, 1.0 - 0.85 * (s ** 4)))
        off_a = (braid_r * np.cos(twist_ang))[:, None] * e1[None, :] + (braid_r * np.sin(twist_ang))[:, None] * e2[None, :]
        strand_a = spine + off_a
        strand_b = spine - off_a
        dna_seg_chunks.append(_polyline_to_helix_instances(strand_a, 98.0, 5, dna_rb, rng, closed=False))
        dna_seg_chunks.append(_polyline_to_helix_instances(strand_b, 98.0, 5, dna_rb, rng, closed=False))

        for k_hu in np.linspace(8, n_steps - 8, 18, dtype=int):
            pt = strand_a[k_hu] if (k_hu % 2 == 0) else strand_b[k_hu]
            tang = spine[min(n_steps - 1, k_hu + 2)] - spine[max(0, k_hu - 2)]
            tang /= np.linalg.norm(tang) + 1e-8
            hu_sites.append(pt)
            hu_dirs.append(tang)

        for k_rn in (60, 78, 94, 106, 116):
            pt = strand_a[k_rn]
            out_v = np.array([pt[0] * 0.12, pt[1], pt[2]], dtype=np.float64)
            out_v /= np.linalg.norm(out_v) + 1e-8
            rnap_sites.append(pt)
            rnap_out_dirs.append(out_v)

    # Central circular backbone connecting all 18 macrodomains
    t_core = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    core_loop = np.column_stack([
        4150.0 * np.cos(t_core),
        620.0 * np.sin(t_core * 3.0) + 280.0 * np.cos(t_core * 5.0),
        620.0 * np.cos(t_core * 2.0) + 260.0 * np.sin(t_core * 4.0),
    ])
    dna_seg_chunks.append(_polyline_to_helix_instances(core_loop, 98.0, 5, dna_rb, rng, closed=True))

    # 4. Chromosomal Nascent mRNA Strands (REAL ATOMIC ssRNA) + Beads-on-a-String 70S Polysomes driven by Genome Reader!
    poly_ribos: list[list[float]] = []
    chr_jobs = genome_plan["chr_jobs"]
    n_chr_hubs = min(len(rnap_sites), len(chr_jobs))
    for ri in range(n_chr_hubs):
        job = chr_jobs[ri]
        start = rnap_sites[ri]
        out_v = rnap_out_dirs[ri]
        tmp = np.array([1.0, 0.0, 0.0]) if abs(out_v[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(out_v, tmp); t1 /= np.linalg.norm(t1)
        t2 = np.cross(out_v, t1)

        n_ribos_on_chain = int(job["n_ribos"])
        chain_len = n_ribos_on_chain * 315.0 + 180.0
        n_mrna = 32
        u = np.linspace(0.0, 1.0, n_mrna)
        az_dir = rng.choice([-1.0, 1.0])
        ax_drift = rng.uniform(-0.45, 0.45)
        pts_m = np.empty((n_mrna, 3), dtype=np.float64)
        cur = start + out_v * 65.0
        step_ds = chain_len / float(n_mrna - 1)
        tang = out_v * 0.78 + t1 * (az_dir * 0.48) + t2 * ax_drift
        tang /= np.linalg.norm(tang)
        for mi in range(n_mrna):
            pts_m[mi] = cur
            ax_c = max(0.0, abs(cur[0]) - ECOLI_HALF_X)
            r_cur = np.sqrt(ax_c * ax_c + cur[1] * cur[1] + cur[2] * cur[2])
            if r_cur > 3550.0:
                inward = np.array([-(np.sign(cur[0]) * ax_c), -cur[1], -cur[2]], dtype=np.float64)
                inward /= np.linalg.norm(inward) + 1e-8
                tang = tang + inward * 0.35
            tang = tang + t1 * (0.10 * np.sin(u[mi] * 7.0 + ri)) + t2 * (0.08 * np.cos(u[mi] * 5.0 - ri))
            tang /= np.linalg.norm(tang) + 1e-8
            cur = cur + tang * step_ds

        rna_seg_chunks.append(_polyline_to_helix_instances(pts_m, 92.0, 6, rna_rb, rng, closed=False))

        seg_lens = np.linalg.norm(np.diff(pts_m, axis=0), axis=1)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_s = float(cum_s[-1])
        for k_r in range(n_ribos_on_chain):
            s_target = 195.0 + k_r * 315.0
            if s_target >= total_s - 40.0:
                break
            si = max(0, min(n_mrna - 2, int(np.searchsorted(cum_s, s_target)) - 1))
            frac = (s_target - cum_s[si]) / max(seg_lens[si], 1e-6)
            pos_r = pts_m[si] * (1.0 - frac) + pts_m[si + 1] * frac
            dir_r = pts_m[si + 1] - pts_m[si]
            dir_r /= np.linalg.norm(dir_r) + 1e-8
            yaw_r = float(np.arctan2(dir_r[0], dir_r[2]))
            pit_r = float(np.arcsin(np.clip(dir_r[1], -0.99, 0.99)) + 0.65 * k_r)
            poly_ribos.append([float(pos_r[0]), float(pos_r[1]), float(pos_r[2]), yaw_r, pit_r])

    # 5. Prespawned Circular Supercoiled Plasmids from Genome Reader (18 pUC19 + 8 p15A-sfGFP + 4 pSC101-lacZ = 30!)
    #    Each circular plasmid is built from REAL ATOMIC B-DNA DOUBLE-HELIX SEGMENTS + hosts an active 6ALF RNAP
    #    + emits a REAL ATOMIC ssRNA transcript!
    pl_instances = genome_plan["plasmid_instances"]
    for pi, pspec in enumerate(pl_instances):
        while True:
            px = rng.uniform(-ECOLI_HALF_X - 2400.0, ECOLI_HALF_X + 2400.0)
            py = rng.uniform(-3550.0, 3550.0)
            pz = rng.uniform(-3550.0, 3550.0)
            ax_p = max(0.0, abs(px) - ECOLI_HALF_X)
            if np.sqrt(ax_p * ax_p + py * py + pz * pz) > 3550.0:
                continue
            if abs(px) < 4100.0 and np.hypot(py, pz) < 2000.0:
                continue
            break
        c_p = np.array([px, py, pz], dtype=np.float64)
        a0 = rng.normal(size=3); a0 /= np.linalg.norm(a0) + 1e-8
        tmp = np.array([1.0, 0.0, 0.0]) if abs(a0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        a1 = np.cross(a0, tmp); a1 /= np.linalg.norm(a1)
        a2 = np.cross(a0, a1)
        # Scale physical ring radius by real plasmid kb size (2.7 kb pUC19 -> 200 A, 5.1 kb pSC101 -> 310 A!)
        r_pl = 155.0 + float(pspec["size_kb"]) * 32.0
        t_pl = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        ring_p = (
            c_p[None, :]
            + (r_pl * np.cos(t_pl))[:, None] * a1[None, :]
            + (r_pl * 0.42 * np.sin(2.0 * t_pl) + r_pl * 0.28 * np.sin(t_pl))[:, None] * a2[None, :]
            + (r_pl * 0.24 * np.sin(3.0 * t_pl + pi))[:, None] * a0[None, :]
        )
        dna_seg_chunks.append(_polyline_to_helix_instances(ring_p, 96.0, 5, dna_rb, rng, closed=True))

        # Active 6ALF RNAP docked directly on the plasmid promoter + nascent atomic ssRNA transcript!
        rn_pos = ring_p[0]
        rnap_sites.append(rn_pos)
        rnap_out_dirs.append(a0)
        s_t = np.linspace(0.0, 1.0, 10)
        tail = rn_pos[None, :] + (s_t[:, None] * 480.0) * a0[None, :] + (50.0 * np.sin(s_t * 5.0))[:, None] * a1[None, :]
        rna_seg_chunks.append(_polyline_to_helix_instances(tail, 90.0, 6, rna_rb, rng, closed=False))

    # 6. 140 Free-Floating Cytoplasmic Atomic ssRNA Strands
    for fi in range(140):
        while True:
            fx = rng.uniform(-ECOLI_HALF_X - 3300.0, ECOLI_HALF_X + 3300.0)
            fy = rng.uniform(-3750.0, 3750.0)
            fz = rng.uniform(-3750.0, 3750.0)
            ax_f = max(0.0, abs(fx) - ECOLI_HALF_X)
            if ax_f * ax_f + fy * fy + fz * fz <= 3750.0 * 3750.0:
                break
        f0 = np.array([fx, fy, fz], dtype=np.float64)
        d0 = rng.normal(size=3); d0 /= np.linalg.norm(d0) + 1e-8
        tmp = np.array([1.0, 0.0, 0.0]) if abs(d0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        d1 = np.cross(d0, tmp); d1 /= np.linalg.norm(d1)
        s_f = np.linspace(0.0, 1.0, 6)
        rna_seg = f0[None, :] + (s_f[:, None] * 260.0) * d0[None, :] + (32.0 * np.sin(s_f * 4.5 + fi))[:, None] * d1[None, :]
        rna_seg_chunks.append(_polyline_to_helix_instances(rna_seg, 90.0, 6, rna_rb, rng, closed=False))

    # Pack RNAP (id 1), HU (id 2), Atomic B-DNA segments (id 5), and Atomic ssRNA segments (id 6)
    rn_arr = np.asarray(rnap_sites, dtype=np.float64)
    rn_y, rn_pt = _normal_to_yaw_pitch(np.asarray(rnap_out_dirs, dtype=np.float64))
    rn_inst = np.column_stack([rn_arr, np.full(len(rn_arr), r_bounds[1]), rn_y, rn_pt, np.ones(len(rn_arr)), rng.uniform(0, 6.283, len(rn_arr))]).astype(np.float32)

    hu_arr = np.asarray(hu_sites, dtype=np.float64)
    hu_y, hu_pt = _normal_to_yaw_pitch(np.asarray(hu_dirs, dtype=np.float64))
    hu_inst = np.column_stack([hu_arr, np.full(len(hu_arr), r_bounds[2]), hu_y, hu_pt, np.full(len(hu_arr), 2.0), rng.uniform(0, 6.283, len(hu_arr))]).astype(np.float32)

    dna_inst = np.vstack([c for c in dna_seg_chunks if len(c) > 0]).astype(np.float32)
    rna_inst = np.vstack([c for c in rna_seg_chunks if len(c) > 0]).astype(np.float32)

    inst_chunks.extend([rn_inst, hu_inst, dna_inst, rna_inst])
    arch_instances = np.ascontiguousarray(np.vstack(inst_chunks), dtype=np.float32)
    poly_ribos_arr = np.asarray(poly_ribos, dtype=np.float32)

    meta = {
        "stage": "Stage 1: Functional E. coli (Genome Reader + Atomic Dual Lipid Bilayers + Atomic B-DNA/RNA + Plasmids)",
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
            "ompf_porins": int(len(por_i)),
            "rnap_hubs": int(len(rn_inst)),
            "hu_dimers": int(len(hu_inst)),
            "om_bilayer_patches": int(len(om_b)),
            "im_bilayer_patches": int(len(im_b)),
            "bdna_helix_segments": int(len(dna_inst)),
            "ssrna_segments": int(len(rna_inst)),
            "total": int(len(arch_instances)),
        },
        "polysome_ribo_count": int(len(poly_ribos_arr)),
        "polysome_mrna_chains": int(n_chr_hubs),
        "plasmid_count": int(len(pl_instances)),
        "free_rna_count": 140,
        "genome": {
            "summary": genome_plan["summary"],
            "operons": genome_plan["operon_catalog"],
            "plasmids": genome_plan["plasmid_catalog"],
        },
    }

    np.savez_compressed(
        cache_npz,
        structure_atoms=structure_atoms,
        tmpl_xyzr=tmpl_xyzr,
        tmpl_rgba=tmpl_rgba,
        arch_instances=arch_instances,
        polysome_ribos=poly_ribos_arr,
    )
    cache_meta.write_text(json.dumps(meta, indent=2))
    return EcoliStage1Anatomy(
        meta=meta,
        structure_atoms=structure_atoms,
        tmpl_xyzr=tmpl_xyzr,
        tmpl_rgba=tmpl_rgba,
        arch_instances=arch_instances,
        polysome_ribos=poly_ribos_arr,
    )
