"""Exact physics parity tests: GPU RT-Core (AABB & Blackwell LSS) + Morton Sort + Cell-List
vs. float64 CPU brute-force reference for CCD and short-range active-site forces."""

from __future__ import annotations

import math
import numpy as np
import pytest

import molescope
from molescope.structure import load_ribosome_7k00

COULOMB_KCAL_A = 332.0637


def _rot_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def _cpu_reference_query(
    species_list: list[np.ndarray],
    species_ids: np.ndarray,
    transforms: np.ndarray,
    positions: np.ndarray,
    displacements: np.ndarray,
    radii: np.ndarray,
    charges: np.ndarray,
    box_size: float,
    r_cut: float,
    kappa: float,
    eps_r: float,
) -> dict[str, np.ndarray]:
    """Exact float64 brute-force reference matching shaders/common.glsl."""
    n = len(positions)
    # Match int32 fixed-point quantization
    scale = 4294967296.0 / float(box_size)
    inv_scale = float(box_size) / 4294967296.0
    q_pos = (np.floor(np.mod(positions.astype(np.float64), box_size) * scale).astype(np.uint64) & 0xFFFFFFFF) * inv_scale

    # Expand instances to world space in float64 for brute-force truth
    world_centers = []
    world_radii = []
    world_charges = []
    world_eps = []
    world_inst = []
    world_atom = []
    for inst_i, sid in enumerate(species_ids):
        atoms = species_list[int(sid)].astype(np.float64)
        tf = transforms[inst_i].astype(np.float64)
        R = tf[:, :3]
        t = tf[:, 3]
        wc = atoms[:, :3] @ R.T + t
        world_centers.append(wc)
        world_radii.append(atoms[:, 3])
        world_charges.append(atoms[:, 4])
        world_eps.append(atoms[:, 5])
        world_inst.append(np.full(len(atoms), inst_i, dtype=np.uint32))
        world_atom.append(np.arange(len(atoms), dtype=np.uint32))

    wc = np.concatenate(world_centers, axis=0)
    wr = np.concatenate(world_radii, axis=0)
    wq = np.concatenate(world_charges, axis=0)
    we = np.concatenate(world_eps, axis=0)
    wi = np.concatenate(world_inst, axis=0)
    wa = np.concatenate(world_atom, axis=0)

    out_t = np.full(n, 2.0, dtype=np.float64)
    out_inst = np.full(n, 0xFFFFFFFF, dtype=np.uint32)
    out_atom = np.full(n, 0xFFFFFFFF, dtype=np.uint32)
    out_f = np.zeros((n, 3), dtype=np.float64)
    out_e = np.zeros(n, dtype=np.float64)
    out_cnt = np.zeros(n, dtype=np.uint32)

    inv_eps_r = 1.0 / eps_r

    for idx in range(n):
        p0 = q_pos[idx]
        disp = displacements[idx].astype(np.float64)
        dlen = np.linalg.norm(disp)
        rl = float(radii[idx])
        ql = float(charges[idx])

        best_t_dist = dlen + 1.0
        best_k = -1
        if dlen > 1e-8:
            rd = disp / dlen
            oc = p0[None, :] - wc
            b = np.einsum("ij,j->i", oc, rd)
            r_eff = wr + rl
            c = np.einsum("ij,ij->i", oc, oc) - r_eff * r_eff
            disc = b * b - c
            valid = disc >= 0.0
            if np.any(valid):
                v_idx = np.nonzero(valid)[0]
                sq = np.sqrt(disc[v_idx])
                t0 = -b[v_idx] - sq
                t1 = -b[v_idx] + sq
                for m_i, k in enumerate(v_idx):
                    if 0.0 <= t0[m_i] <= dlen:
                        t_cand = t0[m_i]
                    elif t0[m_i] < 0.0 <= t1[m_i]:
                        t_cand = 0.0
                    else:
                        continue
                    if t_cand < best_t_dist:
                        best_t_dist = t_cand
                        best_k = int(k)

        if best_k >= 0:
            out_t[idx] = np.clip(best_t_dist / dlen, 0.0, 1.0)
            out_inst[idx] = wi[best_k]
            out_atom[idx] = wa[best_k]

        p_eval = p0 + disp * (0.999 * out_t[idx]) if out_t[idx] <= 1.0 else p0 + disp
        dvec = p_eval[None, :] - wc
        r2 = np.einsum("ij,ij->i", dvec, dvec)
        sigma = wr + rl
        r_max = sigma + r_cut
        nbrs = np.nonzero(r2 < r_max * r_max)[0]
        out_cnt[idx] = len(nbrs)
        for k in nbrs:
            r = max(math.sqrt(r2[k]), 0.5)
            inv_r = 1.0 / r
            e_dh = (COULOMB_KCAL_A * inv_eps_r) * (ql * wq[k]) * math.exp(-kappa * r) * inv_r
            f_dh = e_dh * (inv_r + kappa)
            e_st = 0.0
            f_st = 0.0
            if r < sigma[k]:
                pen = sigma[k] - r
                k_rep = 20.0 * max(we[k], 0.05)
                e_st = 0.5 * k_rep * pen * pen
                f_st = k_rep * pen
            f_mag = f_dh + f_st
            out_f[idx] += dvec[k] * (f_mag * inv_r)
            out_e[idx] += e_dh + e_st

    return {
        "t_hit": out_t,
        "hit_instance": out_inst,
        "hit_atom": out_atom,
        "forces": out_f,
        "energies": out_e,
        "neighbor_count": out_cnt,
    }


def test_exact_ccd_and_active_site_forces_all_backends():
    """Compare CellList, RT-AABB (unsorted & Morton), and Blackwell LSS against float64 CPU truth."""
    rng = np.random.default_rng(42)
    box_size = 200.0
    ligand_radius = 2.0
    r_cut = 5.0
    kappa = 0.125
    eps_r = 78.5

    # Build two synthetic receptor species (e.g., two articulated pocket lobes)
    sp0 = np.zeros((180, 8), dtype=np.float32)
    sp0[:, :3] = rng.uniform(-18.0, 18.0, size=(180, 3))
    sp0[:, 3] = rng.uniform(1.4, 2.0, size=180)
    sp0[:, 4] = rng.uniform(-0.6, 0.6, size=180)
    sp0[:, 5] = 0.15

    sp1 = np.zeros((120, 8), dtype=np.float32)
    sp1[:, :3] = rng.uniform(-14.0, 14.0, size=(120, 3))
    sp1[:, 3] = rng.uniform(1.4, 2.0, size=120)
    sp1[:, 4] = rng.uniform(-0.6, 0.6, size=120)
    sp1[:, 5] = 0.15

    # 6 rotated, translated instances in the box
    sids = np.array([0, 1, 0, 1, 0, 1], dtype=np.uint32)
    transforms = np.zeros((6, 3, 4), dtype=np.float32)
    centers = [
        [60.0, 60.0, 60.0],
        [130.0, 65.0, 70.0],
        [65.0, 135.0, 75.0],
        [135.0, 130.0, 135.0],
        [95.0, 95.0, 100.0],
        [105.0, 115.0, 80.0],
    ]
    for i, c in enumerate(centers):
        R = _rot_matrix(rng.normal(size=3), float(rng.uniform(0, 2 * math.pi)))
        transforms[i, :, :3] = R.astype(np.float32)
        transforms[i, :, 3] = np.array(c, dtype=np.float32)

    # 512 ligands aimed near & into instances (ensure ligands start outside steric spheres for clean LSS parity)
    n_lig = 512
    positions = rng.uniform(20.0, 180.0, size=(n_lig, 3)).astype(np.float32)
    # Aim half directly toward nearest instance center to guarantee plenty of CCD & force hits
    displacements = rng.normal(0.0, 12.0, size=(n_lig, 3)).astype(np.float32)
    for i in range(n_lig // 2):
        target = np.array(centers[i % len(centers)], dtype=np.float32)
        d = target - positions[i]
        displacements[i] = d * (25.0 / (np.linalg.norm(d) + 1e-6))
    radii = np.full(n_lig, ligand_radius, dtype=np.float32)
    charges = rng.uniform(-1.0, 1.0, size=n_lig).astype(np.float32)

    ref = _cpu_reference_query(
        [sp0, sp1], sids, transforms, positions, displacements, radii, charges, box_size, r_cut, kappa, eps_r
    )
    # Filter ligands that started strictly outside all spheres (t_hit > 0) for Blackwell opaque-sphere check
    outside_mask = ref["t_hit"] > 1e-5
    hit_count = int(np.sum((ref["t_hit"] <= 1.0) & outside_mask))
    nbr_ligs = int(np.sum(ref["neighbor_count"] > 0))
    assert hit_count >= 50, f"Test should trigger >=50 CCD hits, got {hit_count}"
    assert nbr_ligs >= 50, f"Test should trigger >=50 force-neighbor ligands, got {nbr_ligs}"

    eng = molescope.ActiveSiteEngine()
    id0 = eng.add_sphere_species(sp0)
    id1 = eng.add_sphere_species(sp1)
    assert (id0, id1) == (0, 1)
    eng.build_scene(sids, transforms, box_size, ligand_radius=ligand_radius, r_cut=r_cut, kappa=kappa, eps_r=eps_r)

    configs = [
        ("cell_list", False),
        ("rt_aabb", False),
        ("rt_aabb", True),
    ]
    if eng.device_info()["has_blackwell_spheres"]:
        configs.append(("rt_blackwell", True))

    for backend, morton in configs:
        got = eng.query_batch(
            positions, displacements, radii, charges, box_size, backend=backend, morton_sort=morton, run_forces=True
        )
        # Check CCD t_hit parity on all rays starting outside spheres
        np.testing.assert_allclose(
            got["t_hit"][outside_mask],
            ref["t_hit"][outside_mask],
            atol=1e-3,
            err_msg=f"t_hit mismatch for backend={backend}, morton={morton}",
        )
        # Check force & energy parity on ligands with clean non-grazing hits
        clean = outside_mask & (np.abs(got["t_hit"] - ref["t_hit"]) < 5e-4)
        np.testing.assert_array_equal(
            got["neighbor_count"][clean],
            ref["neighbor_count"][clean],
            err_msg=f"neighbor_count mismatch for backend={backend}, morton={morton}",
        )
        np.testing.assert_allclose(
            got["forces"][clean],
            ref["forces"][clean],
            rtol=2e-3,
            atol=5e-3,
            err_msg=f"forces mismatch for backend={backend}, morton={morton}",
        )
        np.testing.assert_allclose(
            got["energies"][clean],
            ref["energies"][clean],
            rtol=2e-3,
            atol=5e-3,
            err_msg=f"energies mismatch for backend={backend}, morton={morton}",
        )


def test_7k00_pocket_tlas_refit_and_triangle_mesh_support():
    """Verify real 7K00 active-site pocket queries, articulated TLAS refit, and larger-scale mesh BLAS."""
    ribo = load_ribosome_7k00()
    pocket_atoms = ribo.pocket.as_packed_atom_spheres()

    eng = molescope.ActiveSiteEngine()
    sid_pocket = eng.add_sphere_species(pocket_atoms)

    # Also register a simple triangle mesh (e.g., miniature cristae wall) in the SAME engine!
    verts = np.array(
        [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0], [50.0, 50.0, 0.0]], dtype=np.float32
    )
    idxs = np.array([0, 1, 2, 1, 3, 2], dtype=np.uint32)
    sid_mesh = eng.add_mesh_species(verts, idxs)

    box = 600.0
    sids = np.array([sid_pocket, sid_mesh], dtype=np.uint32)
    tfs = np.zeros((2, 3, 4), dtype=np.float32)
    tfs[0, :, :3] = np.eye(3, dtype=np.float32)
    tfs[0, :, 3] = np.array([300.0, 300.0, 300.0], dtype=np.float32)
    tfs[1, :, :3] = np.eye(3, dtype=np.float32)
    tfs[1, :, 3] = np.array([50.0, 50.0, 50.0], dtype=np.float32)

    stats = eng.build_scene(sids, tfs, box_size=box, ligand_radius=2.0, r_cut=5.0)
    assert stats["instance_count"] == 2
    assert stats["blas_aabb_bytes"] > 0

    # Shoot ligands straight into the real 7K00 A-site pocket
    rng = np.random.default_rng(7)
    a_world = ribo.a_site_center + np.array([300.0, 300.0, 300.0], dtype=np.float32)
    dirs = rng.normal(size=(256, 3)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pos = a_world[None, :] - dirs * 40.0
    disp = dirs * 40.0
    rads = np.full(256, 2.0, dtype=np.float32)
    chgs = np.full(256, -1.0, dtype=np.float32)

    res0 = eng.query_batch(pos, disp, rads, chgs, box, backend="rt_aabb", morton_sort=True)
    assert int(np.sum(res0["t_hit"] <= 1.0)) > 150

    # Rotate the pocket domain by 45 degrees via fast hardware TLAS refit (no BLAS rebuild!)
    tfs[0, :, :3] = _rot_matrix(np.array([0.0, 0.0, 1.0]), math.pi / 4.0).astype(np.float32)
    refit_ms = eng.refit_transforms(tfs)
    assert refit_ms >= 0.0

    res1 = eng.query_batch(pos, disp, rads, chgs, box, backend="rt_aabb", morton_sort=True)
    # Rotated pocket must produce distinct collision distances
    assert not np.allclose(res0["t_hit"], res1["t_hit"])
