# MoleScope

**Open-source computational microscopy** — hardware RT-Core accelerated multi-scale molecular & cellular simulation.

![MoleScope Scaling Past 64 MB L2 on RTX 5080](docs/scaling_cliff.png)

## Headline Technique

MoleScope pushes **instanced protein fold-out** from rendering directly into the physics engine using two-level hardware ray-tracing acceleration structures (**Vulkan 1.4 `TLAS + BLAS`**) and **3D Morton-coherent inline ray queries** (`VK_KHR_ray_query` + Blackwell native hardware spheres `VK_NV_ray_tracing_linear_swept_spheres`):

- **Zero-expansion physics:** **14.21 billion** effective atoms across **100,000 articulated 70S ribosomes** (400,000 rigid domain instances) fit in **~221 MB** of VRAM (vs. **454 GB** uninstanced — **>2,000× compression**).
- **Two-tier surface-pruned BLAS:** Each species compiles offline (with full PDB/mmCIF provenance) into a compact **Solvent-Accessible Surface (SAS) Shell BLAS** (~5× fewer primitives: `7K00` 142,090 heavy atoms → 28,355 exposed Shell+Pocket atoms across 4 articulated domains, **2.04 MB total BLAS**) plus a full-atom **Active-Site / Tunnel Pocket BLAS** (4,420 atoms covering the decoding center, PTC, and exit tunnel).
- **Articulated domains via hardware TLAS refit:** Updating 40,000 articulated domains takes **0.42 ms** (400,000 domains in **4.34 ms**) — zero precomputed 3D electrostatic grids to rebuild.
- **Scales past the 64 MB L2 cache cliff:** `int32` fixed-point spatial coordinates + 4-pass GPU 3D Morton-code (Z-order) radix sort preserve warp coherence across a **100,000× scale jump**, retaining **89.5% of peak throughput** even when the TLAS exceeds L2 by >3×.
- **Portable + Blackwell-native:** Runs on NVIDIA RTX, AMD RDNA, and Intel Arc via standard `VK_KHR_ray_query`, and automatically lights up **native hardware sphere primitives** (`VK_NV_ray_tracing_linear_swept_spheres`) on RTX 50-series (Blackwell) GPUs.
- **Multi-scale ready:** Supports both `add_sphere_species` (atoms, CG beads, cells) and `add_mesh_species` (arbitrary Triangle BLASes for cryo-ET cristae membranes, cell envelopes, tissues, and organs) in the exact same TLAS.

---

## Measured RTX 5080 Scaling Benchmark (`7K00` *E. coli* 70S Ribosome)

Measured on **NVIDIA GeForce RTX 5080** (Vulkan `1.4.357`, 64 MB L2, 16 GB GDDR7) running **131,072** simultaneous continuous-collision + short-range Debye–Hückel/steric active-site queries per batch against real 1.98 Å cryo-EM `7K00` (4 articulated domains/complex: `50S`, `30S_body`, `30S_head`, `tRNA_mRNA`; shared BLAS = **2.04 MB**):

| Complexes ($M$) | Domain Instances | Effective Full Atoms | TLAS VRAM | Hardware Refit | Instanced Cell-List | RT AABB (Unsorted) | RT AABB + Morton (Portable) | **Blackwell LSS + Morton** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 4 | 0.14M | 0.01 MB | 0.03 ms | 2.7 Mq/s (48.3 ms) | 633.1 Mq/s | 586.2 Mq/s | **644.6 Mq/s** (0.20 ms) |
| **10** | 40 | 1.42M | 0.03 MB | 0.04 ms | 2.1 Mq/s (61.4 ms) | 604.1 Mq/s | 601.9 Mq/s | **651.0 Mq/s** (0.20 ms) |
| **100** | 400 | 14.2M | 0.27 MB | 0.05 ms | 1.8 Mq/s (73.8 ms) | 587.5 Mq/s | 566.6 Mq/s | **635.5 Mq/s** (0.21 ms) |
| **1,000** | 4,000 | 142M | 2.65 MB | 0.08 ms | — | 519.0 Mq/s | 576.4 Mq/s | **637.9 Mq/s** (0.21 ms) |
| **10,000** | 40,000 | 1.42B | 26.5 MB | 0.42 ms | — | 530.0 Mq/s | 562.7 Mq/s | **607.0 Mq/s** (0.22 ms) |
| **100,000** | 400,000 | **14.21B** | **218.8 MB** *(>3.4× L2)* | 4.34 ms | — | 475.0 Mq/s | 546.6 Mq/s | **577.2 Mq/s** (0.23 ms) |

*Key takeaways:*
- **353× faster** than a fair two-level instanced spatial-hash cell-list at $M = 100$ (635.5 vs. 1.8 Mq/s).
- **No L2 cache cliff:** Beyond the 64 MB L2 boundary ($M = 100{,}000$, 218.8 MB TLAS), unsorted RT drops 25% due to warp divergence, while 3D Morton sorting recovers **+15% on portable AABB** and **+21.5% on Blackwell native hardware spheres** (GPU 4-pass radix sort = 0.46 ms for 131k ligands; amortized over 8–16 Brownian steps = ~0.03–0.06 ms/step).
- Exact collision (`t_hit`), neighbor count, screened Debye–Hückel + steric forces, and energies are verified against a float64 CPU brute-force reference in `tests/test_rt_accuracy.py`.

---

## Quickstart

Requires Rust (`cargo`), Python 3.11–3.13 (`uv`), a Vulkan 1.4 driver with `VK_KHR_ray_query`, and `glslangValidator` (>= 16.0).

```bash
uv venv --python 3.12
uv pip install numpy scipy zarr pytest matplotlib maturin
.venv/bin/maturin develop --release

# Run exact physics-parity & 7K00 structure tests
.venv/bin/pytest tests/ -v

# Reproduce the M = 1..100,000 scaling-cliff benchmark (writes results/scaling_cliff.{json,png})
.venv/bin/python -m molescope.benchmarks.scaling_cliff
```

## Roadmap

1. **Phase 1 (Complete):** Vulkan 1.4 RT-Core active-site engine (`TLAS + BLAS`, portable `VK_KHR_ray_query` + Blackwell `VK_NV_ray_tracing_linear_swept_spheres`, GPU 3D Morton sort, multi-scale sphere + mesh BLAS) & $M = 1 \dots 100{,}000$ scaling-cliff proof.
2. **Phase 2:** "Ribosome Teapot" quantitative *E. coli* 70S translation engine (Rodnina kinetic proofreading, 12–21 aa/s, ~2 GTP/aa, $10^{-4}$ error rate, antibiotic perturbation suite, Zarr v3 trajectories).
3. **Phase 3:** Decoupled zero-copy Vulkan microscope (instanced sphere impostors, deferred SSAO, active-site cutaway, timeline scrub).
4. **Phase 4:** Whole-mitochondrion cristae mesh (`Triangle BLAS`) + 3D spatial electrodiffusion (`FieldGrid` PNP $\Delta\Psi(\mathbf{x})$ & buffered $\text{H}^+$) → cell → tissue → organ scaling.
