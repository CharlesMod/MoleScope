"""MoleScope Phase 1 Headline Benchmark: Scaling Past the 64 MB L2 Cache Cliff.

Sweeps articulated E. coli 70S ribosome (`7K00`, 1.98 Å cryo-EM) instance count:
    M = 1, 10, 100, 1_000, 10_000, 100_000 complexes
(each composed of 4 articulated SAS Shell+Pocket domains = 28,355 pruned atoms,
representing 142,090 full heavy atoms per 70S -> up to 14.2 BILLION atoms at M=100,000!)

Compares 4 GPU backends on identical int32 fixed-point Brownian active-site queries:
  1. cell_list       : Fair two-level instanced spatial hash baseline
  2. rt_aabb_unsorted: Portable VK_KHR_ray_query TLAS/BLAS (shuffled ligands -> divergence cliff)
  3. rt_aabb_morton  : Portable VK_KHR_ray_query TLAS/BLAS + 3D Morton radix sort
  4. rt_blackwell    : Blackwell native hardware spheres (VK_NV_ray_tracing_linear_swept_spheres)
                       + 3D Morton radix sort
"""

from __future__ import annotations

import json
import math
import signal
import sys
from pathlib import Path

import numpy as np

import molescope
from molescope.structure import load_ribosome_7k00

_STOP_REQUESTED = False


def _on_sigterm(_signum: int, _frame) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("\n[molescope] SIGTERM received from card.Arbiter — checkpointing after current scale...", flush=True)


signal.signal(signal.SIGTERM, _on_sigterm)


def _random_rotations(rng: np.random.Generator, count: int) -> np.ndarray:
    """Uniform random SO(3) rotation matrices (count, 3, 3) float32 via QR / Shoemake."""
    u1 = rng.uniform(0.0, 1.0, size=count)
    u2 = rng.uniform(0.0, 2.0 * math.pi, size=count)
    u3 = rng.uniform(0.0, 2.0 * math.pi, size=count)
    s1 = np.sqrt(1.0 - u1)
    s2 = np.sqrt(u1)
    q = np.stack([s1 * np.sin(u2), s1 * np.cos(u2), s2 * np.sin(u3), s2 * np.cos(u3)], axis=1)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((count, 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def run_scaling_sweep(
    complex_counts: tuple[int, ...] = (1, 10, 100, 1_000, 10_000, 100_000),
    num_ligands: int = 131_072,
    repeats: int = 10,
    run_forces: bool = True,
    out_dir: Path = Path("results"),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ribo = load_ribosome_7k00()
    dev = molescope.device_info()

    # Keep the 4 articulated domains as separate shared BLASes (50S, 30S_body, 30S_head, tRNA_mRNA)
    domains = ribo.shell_domains
    n_dom = len(domains)
    rng = np.random.default_rng(2026)

    print(f"GPU: {dev['name']} (Vulkan {dev['api_version']}, {dev['vram_mb']} MiB VRAM)")
    print(f"Blackwell hardware spheres (LSS): {dev['has_blackwell_spheres']}")
    print(
        f"7K00 template: {len(ribo.full_atoms.pos_radius):,} full atoms -> "
        f"{sum(len(d.pos_radius) for d in domains):,} pruned SAS+Pocket atoms across {n_dom} domains\n"
    )

    eng = molescope.ActiveSiteEngine()
    for d in domains:
        eng.add_sphere_species(d.as_packed_atom_spheres())

    rows: list[dict] = []

    for m_complexes in complex_counts:
        if _STOP_REQUESTED:
            break
        # Maintain constant physiological packing density (~340 Å center-to-center spacing)
        # so ligands encounter active sites at the same local rate at every scale!
        spacing = 340.0
        side_n = max(1, math.ceil(m_complexes ** (1.0 / 3.0)))
        box_size = float(side_n * spacing + 200.0)

        # Place M complexes on a jittered 3D lattice with random orientations
        gx = np.arange(m_complexes, dtype=np.int64)
        ix = gx % side_n
        iy = (gx // side_n) % side_n
        iz = gx // (side_n * side_n)
        centers = np.stack([ix, iy, iz], axis=1).astype(np.float32) * spacing + 150.0
        centers += rng.uniform(-35.0, 35.0, size=centers.shape).astype(np.float32)
        rots = _random_rotations(rng, m_complexes)

        # Expand into M * n_dom articulated domain instances
        total_inst = m_complexes * n_dom
        sids = np.tile(np.arange(n_dom, dtype=np.uint32), m_complexes)
        tfs = np.zeros((total_inst, 3, 4), dtype=np.float32)
        for d_idx, dom in enumerate(domains):
            sl = slice(d_idx, total_inst, n_dom)
            tfs[sl, :, :3] = rots
            # World center = complex_center + R @ domain.origin
            shifted = centers + np.einsum("nij,j->ni", rots, dom.origin)
            tfs[sl, :, 3] = shifted

        stats = eng.build_scene(
            sids,
            tfs,
            box_size=box_size,
            ligand_radius=2.0,
            r_cut=5.0,
            build_blackwell_lss=dev["has_blackwell_spheres"],
        )

        # Generate spatially SHUFFLED diffusing ligands clustered near complexes (realistic docking encounters)
        chosen_c = centers[rng.integers(0, m_complexes, size=num_ligands)]
        offsets = rng.normal(0.0, 110.0, size=(num_ligands, 3)).astype(np.float32)
        positions = np.mod(chosen_c + offsets, box_size).astype(np.float32)
        # Shuffle order explicitly to test warp divergence without Morton sorting!
        perm = rng.permutation(num_ligands)
        positions = np.ascontiguousarray(positions[perm])
        displacements = rng.normal(0.0, 8.0, size=(num_ligands, 3)).astype(np.float32)
        radii = np.full(num_ligands, 2.0, dtype=np.float32)
        charges = rng.uniform(-1.0, 1.0, size=num_ligands).astype(np.float32)

        # Warmup & measure TLAS refit (articulating all M*4 domains in-place!)
        refit_ms = eng.refit_transforms(tfs)

        row: dict = {
            "complexes": m_complexes,
            "instances": total_inst,
            "effective_pruned_atoms": stats["effective_atom_count"],
            "effective_full_atoms": m_complexes * len(ribo.full_atoms.pos_radius),
            "blas_mb": (stats["blas_aabb_bytes"] + stats["blas_interact_bytes"]) / (1024 * 1024),
            "blas_lss_mb": stats["blas_lss_bytes"] / (1024 * 1024),
            "tlas_mb": (stats["tlas_aabb_bytes"] + stats["tlas_interact_bytes"]) / (1024 * 1024),
            "tlas_lss_mb": stats["tlas_lss_bytes"] / (1024 * 1024),
            "refit_ms": refit_ms,
            "backends": {},
        }

        # Run baselines (skip cell_list only if M > 1000 where 3x3x3 brute scan takes many seconds)
        configs = [
            ("rt_aabb_unsorted", "rt_aabb", False),
            ("rt_aabb_morton", "rt_aabb", True),
        ]
        if dev["has_blackwell_spheres"]:
            configs.append(("rt_blackwell_morton", "rt_blackwell", True))
        if m_complexes <= 100:
            configs.insert(0, ("cell_list", "cell_list", False))

        for label, be, morton in configs:
            # 1 warmup call
            eng.query_batch(
                positions, displacements, radii, charges, box_size,
                backend=be, morton_sort=morton, run_forces=run_forces, repeats=1,
            )
            rep = 2 if be == "cell_list" else repeats
            out = eng.query_batch(
                positions, displacements, radii, charges, box_size,
                backend=be, morton_sort=morton, run_forces=run_forces, repeats=rep,
            )
            mqps = (num_ligands / (out["query_ms"] * 1e-3)) / 1e6
            row["backends"][label] = {
                "query_ms": out["query_ms"],
                "sort_ms": out["sort_ms"],
                "mqps": mqps,
                "hits": int(np.sum(out["t_hit"] <= 1.0)),
            }

        rows.append(row)
        # Checkpoint partial results after each scale so preemption never loses progress
        (out_dir / "scaling_cliff.json").write_text(
            json.dumps(
                {
                    "device": dev,
                    "num_ligands": num_ligands,
                    "run_forces": run_forces,
                    "rows": rows,
                },
                indent=2,
            )
        )
        b = row["backends"]
        parts = [
            f"M={m_complexes:7,d} ({total_inst:7,d} inst, {row['effective_full_atoms']/1e9:5.2f}B atoms, "
            f"TLAS={row['tlas_mb']:5.1f}MB, refit={refit_ms:5.2f}ms)"
        ]
        for k in ("cell_list", "rt_aabb_unsorted", "rt_aabb_morton", "rt_blackwell_morton"):
            if k in b:
                parts.append(f"{k}={b[k]['mqps']:6.1f} Mq/s ({b[k]['query_ms']:5.2f}ms)")
        print(" | ".join(parts))

    report = {
        "device": dev,
        "num_ligands": num_ligands,
        "run_forces": run_forces,
        "rows": rows,
    }
    (out_dir / "scaling_cliff.json").write_text(json.dumps(report, indent=2))
    _plot_scaling(report, out_dir / "scaling_cliff.png")
    return report


def _plot_scaling(report: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["rows"]
    ms = [r["complexes"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)
    styles = {
        "cell_list": ("Instanced Cell-List (baseline)", "#888888", "s--"),
        "rt_aabb_unsorted": ("RT-Core AABB (unsorted — divergence cliff)", "#e07a5f", "o-."),
        "rt_aabb_morton": ("RT-Core AABB + 3D Morton Sort (portable)", "#3d85c6", "o-"),
        "rt_blackwell_morton": ("Blackwell Hardware Spheres (LSS) + Morton", "#2ecc71", "D-"),
    }
    for key, (label, color, fmt) in styles.items():
        xs = [r["complexes"] for r in rows if key in r["backends"]]
        ys = [r["backends"][key]["mqps"] for r in rows if key in r["backends"]]
        if xs:
            ax1.plot(xs, ys, fmt, color=color, linewidth=2.2, markersize=6, label=label)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Articulated 70S Ribosome Complexes (M)")
    ax1.set_ylabel("Throughput (Million Active-Site Queries / sec)")
    ax1.set_title(f"Scaling Past 64 MB L2 ({report['device']['name']})")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.5)

    # Panel 2: VRAM Footprint vs Flat Uninstanced Atom Storage
    tlas_blas_mb = [r["blas_mb"] + r["tlas_mb"] for r in rows]
    flat_gb_as_mb = [r["effective_full_atoms"] * 32.0 / (1024 * 1024) for r in rows]
    ax2.plot(ms, flat_gb_as_mb, "--", color="#c0392b", linewidth=2.0, label="Uninstanced Flat Atoms (32 B/atom)")
    ax2.plot(ms, tlas_blas_mb, "o-", color="#2ecc71", linewidth=2.2, label="MoleScope Two-Tier TLAS + BLAS")
    ax2.axhline(64.0, color="#f39c12", linestyle=":", linewidth=1.6, label="RTX 5080 L2 Cache (64 MB)")
    ax2.axhline(16384.0, color="#8e44ad", linestyle=":", linewidth=1.6, label="RTX 5080 VRAM (16 GB)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Articulated 70S Ribosome Complexes (M)")
    ax2.set_ylabel("GPU Memory Footprint (MB)")
    ax2.set_title("Zero-Expansion Memory Scaling (up to 14.2B Atoms)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    run_scaling_sweep()
