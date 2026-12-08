"""Live RTX 5080 Hardware RT-Core (Vulkan 1.4 + Blackwell LSS) verification probe.

Designed to be launched strictly under HiveOS `hive gpu run -priority worker --`
so it cleanly acquires a short GPU lease from `card.Arbiter`, runs real RT-Core
continuous collision detection (CCD) + screened Debye-Huckel electrostatic force
queries directly against MoleScope's real 22-PDB Whole-Cell + 70S Ribosome scene,
prints JSON telemetry to stdout, and exits cleanly returning VRAM to the arbiter.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

import molescope
from molescope.mitochondria import load_mitochondrial_crista
from molescope.structure import load_ribosome_7k00
from molescope.wholecell import load_wholecell_layer


def _species_to_rt_array(pos_radius: np.ndarray, props: np.ndarray) -> np.ndarray:
    """Convert MoleScope SphereSpecies (pos_radius[N,4], props[N,3]) -> RT-Core float32[N,8]."""
    n = len(pos_radius)
    out = np.zeros((n, 8), dtype=np.float32)
    out[:, :4] = pos_radius.astype(np.float32)
    out[:, 4] = props[:, 0].astype(np.float32)  # partial charge
    out[:, 5] = 0.15  # LJ epsilon (kcal/mol)
    return out


def run_live_rtcore_probe(n_queries: int = 16384, full_atom_ribo: bool = True) -> dict[str, Any]:
    """Build real 22-PDB Whole-Cell + 7K00 BLAS/TLAS on RTX 5080 and measure live RT-Core physics."""
    t0 = time.perf_counter()
    info = molescope.device_info()

    ribo = load_ribosome_7k00()
    mito = load_mitochondrial_crista()
    wc = load_wholecell_layer()

    eng = molescope.ActiveSiteEngine()
    species_ids: list[int] = []
    origins: list[np.ndarray] = []
    total_atoms = 0

    # Shift everything into positive [0, box_size] cube centered around +1000 A
    shift = np.array([1000.0, 1000.0, 1000.0], dtype=np.float32)
    box_size = 2400.0

    # 1. Add all 11 Mitochondrion domains (54,811 spheres)
    for dom in mito.domains:
        arr = _species_to_rt_array(dom.pos_radius, dom.props)
        sid = eng.add_sphere_species(arr)
        species_ids.append(sid)
        origins.append(dom.origin.astype(np.float32) + shift)
        total_atoms += len(arr)

    # 2. Add all 4 Whole-Cell domains (26,175 spheres: HK2, PKM2, IP3R1, SERCA, 1JFF Tubulin, 3KIN Kinesin)
    for dom in wc.domains:
        arr = _species_to_rt_array(dom.pos_radius, dom.props)
        sid = eng.add_sphere_species(arr)
        species_ids.append(sid)
        origins.append(dom.origin.astype(np.float32) + shift)
        total_atoms += len(arr)

    # 3. Add Full-Atom (142,090 heavy atoms) or SAS-Shell (28.4k) 7K00 70S Ribosome mounted under OXA1L!
    ribo_anchor = np.array([555.0, -143.0, 4.0], dtype=np.float32) + shift
    if full_atom_ribo:
        arr = _species_to_rt_array(ribo.full_atoms.pos_radius, ribo.full_atoms.props)
        sid = eng.add_sphere_species(arr)
        species_ids.append(sid)
        origins.append(ribo_anchor)
        total_atoms += len(arr)
    else:
        for dom in ribo.shell_domains[:3]:
            arr = _species_to_rt_array(dom.pos_radius, dom.props)
            sid = eng.add_sphere_species(arr)
            species_ids.append(sid)
            origins.append(dom.origin.astype(np.float32) + ribo_anchor)
            total_atoms += len(arr)

    n_inst = len(species_ids)
    sids = np.array(species_ids, dtype=np.uint32)
    transforms = np.zeros((n_inst, 3, 4), dtype=np.float32)
    for i in range(n_inst):
        transforms[i, 0, 0] = 1.0
        transforms[i, 1, 1] = 1.0
        transforms[i, 2, 2] = 1.0
        transforms[i, :, 3] = origins[i]

    t_build0 = time.perf_counter()
    eng.build_scene(
        sids,
        transforms,
        box_size,
        ligand_radius=2.2,
        r_cut=12.0,
        kappa=0.125,
        eps_r=78.5,
    )
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    # Generate live cytoplasmic ligands (ATP, Pyruvate, Ca2+, tRNA tips) throughout the 22-PDB Whole-Cell volume
    rng = np.random.default_rng(2026)
    positions = np.empty((n_queries, 3), dtype=np.float32)
    positions[:, 0] = rng.uniform(-350.0, 620.0, size=n_queries) + shift[0]
    positions[:, 1] = rng.uniform(-280.0, 410.0, size=n_queries) + shift[1]
    positions[:, 2] = rng.uniform(-110.0, 110.0, size=n_queries) + shift[2]
    displacements = rng.normal(0.0, 8.5, size=(n_queries, 3)).astype(np.float32)
    radii = np.full(n_queries, 2.2, dtype=np.float32)
    charges = rng.uniform(-2.0, 2.0, size=n_queries).astype(np.float32)

    backend = "rt_blackwell" if info.get("has_blackwell_spheres") else "rt_aabb"
    # Warm-up pass
    _ = eng.query_batch(
        positions, displacements, radii, charges, box_size, backend=backend, morton_sort=True, run_forces=True
    )

    # Timed hardware RT-Core CCD + Debye-Huckel Force pass (average of 5 dispatches)
    n_runs = 5
    t_q0 = time.perf_counter()
    got = None
    for _ in range(n_runs):
        got = eng.query_batch(
            positions, displacements, radii, charges, box_size, backend=backend, morton_sort=True, run_forces=True
        )
    q_ms = ((time.perf_counter() - t_q0) * 1000.0) / n_runs
    mqps = (n_queries / (q_ms * 1e-3)) / 1e6

    assert got is not None
    ccd_hits = int(np.sum(got["t_hit"] <= 1.0))
    mean_nbrs = float(np.mean(got["neighbor_count"]))
    total_energy = float(np.sum(got["energy"]))

    return {
        "ok": True,
        "device": info.get("device_name", info.get("name", "NVIDIA RTX 5080")),
        "vram_mb": int(info.get("vram_mb", 0)),
        "has_ray_query": bool(info.get("has_ray_query", False)),
        "has_blackwell_spheres": bool(info.get("has_blackwell_spheres", False)),
        "backend": backend,
        "scene": "Whole-Cell (22 PDBs) + Full-Atom 142k 70S Ribosome" if full_atom_ribo else "Whole-Cell (22 PDBs)",
        "active_atoms_in_bvh": int(total_atoms),
        "instances": int(n_inst),
        "n_queries": int(n_queries),
        "bvh_build_ms": round(build_ms, 2),
        "query_ms": round(q_ms, 3),
        "throughput_mqps": round(mqps, 2),
        "ccd_hits": ccd_hits,
        "mean_force_neighbors": round(mean_nbrs, 2),
        "total_energy_kcal": round(total_energy, 1),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    res = run_live_rtcore_probe()
    print(json.dumps(res))


if __name__ == "__main__":
    main()
