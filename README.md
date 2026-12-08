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
# Launch the interactive WebGL2 Computational Microscope (70S Ribosome + Self-Stitch + DNA Replisome)
.venv/bin/python -m molescope.microscope --host 0.0.0.0 --port 8765
```

---

## Phase 2 — "Ribosome Teapot" Quantitative *E. coli* 70S Translation Engine

Grounds real 1.98 Å cryo-EM `7K00` A-site vestibule geometry (via Vulkan RT-Core `calibrate_asite_capture_rt`) into a continuous-time Gillespie KMC implementation of the 37 °C Rodnina / Rudorf elongation & Hopfield–Ninio kinetic proofreading cycle (`python/molescope/kinetics.py`), persisted in versioned **Zarr v3** (`molescope-zarr-v1`, `python/molescope/schema.py`) and coupled live to the 3D articulated 70S ribosome in the WebGL2 Microscope:

| Condition (37 °C, 256 replicas × 120 codons) | Elongation Rate | Energy Cost | Missense Error | Dominant Trapped State |
|---|---:|---:|---:|---|
| **Wild-Type *E. coli* 70S** (`1.5 mM GTP / 0.15 mM GDP`) | **17.7 aa/s** *(12–21)* | **2.036 GTP/aa** *(>2.0)* | **5.2 × 10⁻⁴** *(10⁻⁴–10⁻³)* | Cycling freely (`IDLE_EMPTY_A` 19%) |
| **+ Streptomycin** (decoding center A1492/A1493) | 11.5 aa/s | 2.470 GTP/aa | **7.6 × 10⁻²** *(~146× jump)* | `CODON_RECOGNITION` (48%) |
| **+ Fusidic Acid** (locks EF-G·GDP) | **0.20 aa/s** *(88× drop)* | 2.036 GTP/aa | 5.2 × 10⁻⁴ | **`POST_TRANSLOCATION` (100%)** |
| **+ Chloramphenicol** (blocks 23S PTC) | **0.41 aa/s** *(43× drop)* | 2.036 GTP/aa | 5.2 × 10⁻⁴ | **`PEPTIDYL_TRANSFER` (95%)** |
| **Low GTP / High GDP** (`0.05 mM / 1.5 mM`) | **1.00 aa/s** *(18× drop)* | 2.036 GTP/aa | 5.2 × 10⁻⁴ | `IDLE_EMPTY_A` (50%) |

- **Exact integer conservation ledger:** `dGTP == dGDP == dPi == 2 * aa_incorporated + proofreading_rejections + in_flight` verified at every single KMC event boundary (`tests/test_ribosome_phys.py`).
- **Interactive WebGL2 Microscope (`python -m molescope.microscope`):** Deferred QuteMol SSAO + cellVIEW silhouette ink + solid cutaway across 3 live scenes:
  1. **70S Ribosome (Phase 2):** Live `7K00` mechano-chemical coupling (B3 intersubunit ratchet + h28 head swivel driven by real Rodnina frames) + live Drug & GTP/GDP Perturbation Switchboard + nascent `tufA` peptide & red missense highlights.
  2. **Self-Stitch (RT-Core):** Unbiased GPU RT-Core viscous BAOAB Langevin self-stitching (`6N7V` 6-mer helicase: `E: +250.6 → -443.5 kcal/mol`, `0` clashes, `Q_nat: 73.0%`, zero target biasing).
  3. **DNA Replisome:** Coaxial `1T7P` Replicase + `6N7V` Hexameric Helicase with live Watson–Crick A/G/T/C incorporation & spontaneous downstream unzipping.

## Roadmap

1. **Phase 1 (Complete):** Vulkan 1.4 RT-Core active-site engine (`TLAS + BLAS`, portable `VK_KHR_ray_query` + Blackwell `VK_NV_ray_tracing_linear_swept_spheres`, GPU 3D Morton sort, multi-scale sphere + mesh BLAS) & $M = 1 \dots 100{,}000$ scaling-cliff proof.
2. **Phase 2 (Complete):** "Ribosome Teapot" quantitative *E. coli* 70S translation engine (Rodnina 37 °C kinetic proofreading, 17.7 aa/s, 2.036 GTP/aa, $5.2 \times 10^{-4}$ missense rate, streptomycin/fusidic/chloramphenicol/GTP-GDP perturbation suite, exact integer conservation ledger, Zarr v3 trajectories, and live WebGL2 Microscope coupling).
3. **Phase 3 (Next):** Whole-mitochondrion cristae mesh (`Triangle BLAS`) + 3D spatial electrodiffusion (`FieldGrid` PNP $\Delta\Psi(\mathbf{x})$ & buffered $\text{H}^+$) + ATP synthase / respiratory chain coupling → cell → tissue → organ scaling.
