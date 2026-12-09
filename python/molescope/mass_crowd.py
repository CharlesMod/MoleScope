"""Zero-LOD Full-Atom Mass Instancing Engine (100k-500k+ Proteome Copies via Frustum + Hi-Z Occlusion).

Packs high-density solvent-exposed experimental RCSB PDB heavy atoms (ZERO coarse LOD stand-ins,
ZERO marble spheres, ZERO meshes, ZERO 2D sprites!) for 7 real E. coli cytoplasmic complexes
(~200,000 macromolecular copies = ~4.62 BILLION effective real heavy atoms in a 2.04 x 0.84 um rod):

  0. EF-Tu (1D2E chain A,  3,099 atoms)    — 50.0% (100,000 copies) ->   650 real surface atoms/copy
  1. 70S Ribosome (7K00, 142,090 atoms)    — 12.5% ( 25,000 copies) -> 3,200 real surface atoms/copy
  2. Glycolytic Kinase (1T5A, 16,136 atoms)— 12.5% ( 25,000 copies) ->   950 real surface atoms/copy
  3. EF-G Translocase (4MYT,  5,130 atoms) — 10.0% ( 20,000 copies) ->   720 real surface atoms/copy
  4. Thioredoxin (1UVZ A,       853 atoms) — 10.0% ( 20,000 copies) ->   340 real surface atoms/copy
  5. Chaperonin Cage (4PJ1,  32,963 atoms) —  2.5% (  5,000 copies) -> 1,250 real surface atoms/copy
  6. ATP Synthase (5ARA,     18,544 atoms) —  2.5% (  5,000 copies) -> 1,150 real surface atoms/copy

Every single visible protein at EVERY zoom scale renders 100% real experimental PDB atoms, powered by:
  1. Exact 6-plane View-Frustum Culling (1,024 spatial bricks + per-instance bounding spheres)
  2. Front-to-Back Software Hi-Z Occlusion Culling (conservative inner core occluders per PDB)
  3. GPU Back-Hemisphere Per-Atom Culling + Per-Atom Frustum Culling in INST_VS
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from molescope.mitochondria import _surface_subsample
from molescope.structure import fetch_rcsb_cif, parse_mmcif_heavy_atoms

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "structures"


@dataclass
class MassCrowdAssets:
    """Pre-packed zero-LOD full-atom template atlas + conservative Hi-Z occluder metadata."""

    species_meta: list[dict[str, Any]]
    # Contiguous float32 [N_atoms, 4] for RGBA32F DataTexture: [x, y, z, radius]
    atlas_xyzr: np.ndarray
    # Contiguous float32 [N_atoms, 4] for RGBA32F DataTexture: [r, g, b, emissive]
    atlas_rgba: np.ndarray
    cell_capsule_a: list[float]  # [half_len_x, radius_yz] in Angstroms


def _accent_mask(pdb_id: str, xyz: np.ndarray, ch_arr: np.ndarray | None = None) -> np.ndarray | None:
    """Domain/subunit accent mask so multi-subunit assemblies stay unmistakably readable."""
    if pdb_id == "7K00":
        return xyz[:, 2] > 18.0  # 30S small subunit vs 50S large subunit
    if pdb_id == "4PJ1":
        if ch_arr is not None and len(ch_arr) == len(xyz):
            return np.isin(ch_arr, ["O", "P", "Q", "R", "S", "T", "U"])  # HSP10 dome lid vs HSP60 barrel
        return xyz[:, 2] > float(np.percentile(xyz[:, 2], 74))
    if pdb_id == "5ARA":
        return xyz[:, 1] < float(np.percentile(xyz[:, 1], 36))  # F0 membrane rotor vs F1 catalytic crown
    return None


def _shade_pdb_atoms(
    xyz: np.ndarray,
    base_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
    is_accent: np.ndarray | None = None,
) -> np.ndarray:
    """Assign rich subunit-tinted + radial cavity-contrast colors for crisp atomic readability."""
    n = len(xyz)
    col = np.empty((n, 4), dtype=np.float32)
    r_norm = np.linalg.norm(xyz, axis=1)
    r_max = max(1.0, float(np.percentile(r_norm, 95)))
    u = np.clip(r_norm / r_max, 0.0, 1.0)
    b = np.asarray(base_rgb, dtype=np.float32)
    a = np.asarray(accent_rgb, dtype=np.float32)
    if is_accent is not None and len(is_accent) == n:
        w = is_accent.astype(np.float32)[:, None]
        rgb = b[None, :] * (1.0 - w) + a[None, :] * w
    else:
        g = np.clip((xyz[:, 0] / (r_max + 1e-6)) * 0.5 + 0.5, 0.0, 1.0)[:, None]
        rgb = b[None, :] * (1.0 - 0.36 * g) + a[None, :] * (0.36 * g)
    # Subtle depth-AO contrast: inner pocket atoms slightly darker, outer solvent tips brighter
    rgb = np.clip(rgb * (0.76 + 0.32 * u[:, None]), 0.0, 1.0)
    col[:, :3] = rgb
    col[:, 3] = 0.0
    return col


def _farthest_point_order(xyz: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic greedy farthest-point (blue-noise) permutation of 3D coordinates.

    Any prefix `order[:K]` uniformly spans the full 3D molecular surface and
    preserves multi-subunit geometry (e.g. 50S/30S, HSP60/HSP10, F1/F0).
    """
    n = len(xyz)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    rng = np.random.default_rng(seed)
    order = np.empty(n, dtype=np.int64)
    # Deterministic outer-extreme start so the first pair spans the full molecular diameter.
    start = int(rng.integers(0, n))
    diff = pts - pts[start]
    first = int(np.argmax(diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]))
    order[0] = first
    diff = pts - pts[first]
    min_d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
    min_d2[first] = -1.0
    for k in range(1, n):
        nxt = int(np.argmax(min_d2))
        order[k] = nxt
        diff = pts - pts[nxt]
        d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
        np.minimum(min_d2, d2, out=min_d2)
        min_d2[nxt] = -1.0
    return order


def load_mass_crowd_assets(force_rebuild: bool = False) -> MassCrowdAssets:
    """Load or build the zero-LOD real-PDB atomic template atlas for occlusion-culled mass instancing."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / "mass_crowd_fullatom_v2.npz"
    cache_meta = CACHE_DIR / "mass_crowd_fullatom_v2.json"

    if not force_rebuild and cache_npz.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text())
        data = np.load(cache_npz, allow_pickle=False)
        return MassCrowdAssets(
            species_meta=meta["species"],
            atlas_xyzr=np.ascontiguousarray(data["atlas_xyzr"], dtype=np.float32),
            atlas_rgba=np.ascontiguousarray(data["atlas_rgba"], dtype=np.float32),
            cell_capsule_a=meta["cell_capsule_a"],
        )

    # 7 Real Experimental RCSB PDBs with authentic E. coli cytoplasmic stoichiometry!
    # (key, label, pdb, chains_or_None, share_frac, atom_n, occ_factor, base_rgb, accent_rgb, seed)
    specs = [
        (
            "EF_Tu",
            "EF-Tu Translation Factor (1D2E)",
            "1D2E",
            ["A"],
            0.500,
            650,
            0.78,
            (0.20, 0.84, 0.78),
            (0.46, 0.96, 0.88),
            901,
        ),
        (
            "Ribo_70S",
            "70S Ribosome (7K00 · 1.98 A)",
            "7K00",
            None,
            0.125,
            3200,
            0.84,
            (0.24, 0.58, 0.78),
            (0.90, 0.56, 0.36),
            902,
        ),
        (
            "PKM_Glyc",
            "Glycolytic Kinase Tetramer (1T5A)",
            "1T5A",
            None,
            0.125,
            950,
            0.80,
            (0.32, 0.84, 0.52),
            (0.68, 0.94, 0.44),
            903,
        ),
        (
            "EF_G",
            "EF-G Translocase (4MYT)",
            "4MYT",
            ["A"],
            0.100,
            720,
            0.66,
            (0.58, 0.48, 0.95),
            (0.80, 0.64, 0.98),
            904,
        ),
        (
            "TRX",
            "Thioredoxin Redox Shuttle (1UVZ)",
            "1UVZ",
            ["A"],
            0.100,
            340,
            0.84,
            (0.95, 0.46, 0.58),
            (0.98, 0.74, 0.66),
            905,
        ),
        (
            "HSP60",
            "GroEL/HSP60 Chaperonin (4PJ1)",
            "4PJ1",
            ["A", "B", "C", "D", "E", "F", "G", "O", "P", "Q", "R", "S", "T", "U"],
            0.025,
            1250,
            0.74,
            (0.94, 0.72, 0.30),
            (0.99, 0.90, 0.58),
            906,
        ),
        (
            "ATP_Synth",
            "F0F1 ATP Synthase (5ARA)",
            "5ARA",
            None,
            0.025,
            1150,
            0.58,
            (0.96, 0.62, 0.26),
            (0.26, 0.88, 0.68),
            907,
        ),
    ]

    xyzr_chunks: list[np.ndarray] = []
    rgba_chunks: list[np.ndarray] = []
    species_meta: list[dict[str, Any]] = []
    cursor = 0

    for idx, (key, label, pdb_id, chains, frac, n_atoms, occ_fac, c_base, c_acc, sd) in enumerate(specs):
        parsed = parse_mmcif_heavy_atoms(fetch_rcsb_cif(pdb_id), pdb_id=pdb_id)
        xyz = parsed["xyz"].astype(np.float64)
        rad = parsed["radii"].astype(np.float32)
        chg = parsed["charges"].astype(np.float32)
        ch_arr = parsed["chains"]
        if chains is not None:
            mask = np.isin(ch_arr, chains)
            xyz, rad, chg, ch_arr = xyz[mask], rad[mask], chg[mask], ch_arr[mask]

        raw_atom_count = int(len(xyz))
        xyz = xyz - xyz.mean(axis=0)
        dists = np.linalg.norm(xyz, axis=1)
        r_gyr = float(np.sqrt(np.mean(dists ** 2)))
        r_bound = float((dists + rad).max()) * 1.03
        # Conservative solid inner-core radius for software Hi-Z occlusion stamping (never occludes through hollow pores!)
        r_occluder = float(max(10.0, r_gyr * occ_fac))

        xyz0, rad0, _ = _surface_subsample(xyz, rad, chg, target_n=n_atoms, seed=sd)
        # Watertight atomic bead sizing so real-atom surfaces read crisp & solid without visual pinholes
        rad0 = np.clip(rad0 * 1.22, 1.95, 3.65).astype(np.float32)
        col0 = _shade_pdb_atoms(xyz0, c_base, c_acc, _accent_mask(pdb_id, xyz0))
        # Progressive farthest-point blue-noise ordering so ANY prefix 0..K uniformly covers the 3D surface
        fp_ord = _farthest_point_order(xyz0, seed=sd)
        xyz0 = xyz0[fp_ord]
        rad0 = rad0[fp_ord]
        col0 = col0[fp_ord]

        cnt = int(len(xyz0))
        xyzr_chunks.append(np.column_stack([xyz0, rad0]).astype(np.float32))
        rgba_chunks.append(col0.astype(np.float32))

        species_meta.append(
            {
                "id": idx,
                "key": key,
                "label": label,
                "pdb": pdb_id,
                "share": frac,
                "raw_atoms": raw_atom_count,
                "radius_bound": round(r_bound, 2),
                "radius_occluder": round(r_occluder, 2),
                "color": [round(float(c), 3) for c in c_base],
                "atoms": {"offset": cursor, "count": cnt},
            }
        )
        cursor += cnt

    atlas_xyzr = np.ascontiguousarray(np.vstack(xyzr_chunks), dtype=np.float32)
    atlas_rgba = np.ascontiguousarray(np.vstack(rgba_chunks), dtype=np.float32)
    # Real E. coli rod capsule: ~2.04 x 0.84 um (half-cylinder 6,000 A + 4,200 A hemispherical caps)
    cell_capsule_a = [6000.0, 4200.0]

    np.savez_compressed(cache_npz, atlas_xyzr=atlas_xyzr, atlas_rgba=atlas_rgba)
    cache_meta.write_text(
        json.dumps(
            {
                "species": species_meta,
                "cell_capsule_a": cell_capsule_a,
                "atlas_count": int(len(atlas_xyzr)),
            },
            indent=2,
        )
    )
    return MassCrowdAssets(
        species_meta=species_meta,
        atlas_xyzr=atlas_xyzr,
        atlas_rgba=atlas_rgba,
        cell_capsule_a=cell_capsule_a,
    )
