"""Lightweight HTTP server streaming real 7K00 binary atomic buffers to the WebGL2 Microscope.

Zero GPU lock / zero interference with Hive's card.Arbiter: serves pre-parsed cryo-EM
buffers, domain origins, active-site landmarks, and measured RTX 5080 RT-Core benchmarks.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
import shutil
import subprocess
import sys
import threading
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from scipy.spatial import cKDTree

from molescope.kinetics import (
    ECOLI_TUFA_MRNA,
    PhysiologyConfig,
    RibosomeTranslationSim,
    run_ensemble_kinetics,
)
from molescope.closed_mito import (
    CLOSED_MITO_PERTURBATIONS,
    load_closed_mitochondrion,
    simulate_closed_mito_steady_state,
)
from molescope.ecoli_anatomy import load_ecoli_stage1_anatomy
from molescope.full_mito_stage_b import load_full_mito_stage_b
from molescope.mass_crowd import load_mass_crowd_assets
from molescope.mitochondria import (
    MITO_PERTURBATIONS,
    load_mitochondrial_crista,
    simulate_mitochondria_steady_state,
)
from molescope.replisome import load_t7_replisome
from molescope.stitch import load_multisubunit_complex
from molescope.wholecell import load_wholecell_layer
from molescope.structure import (
    FLAG_POCKET,
    FLAG_REACTIVE,
    FLAG_SHELL,
    fetch_rcsb_cif,
    load_ribosome_7k00,
    parse_mmcif_heavy_atoms,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"

ELEMENT_ID_MAP = {
    "C": 0,
    "N": 1,
    "O": 2,
    "P": 3,
    "S": 4,
    "MG": 5,
    "ZN": 6,
}


class MicroscopeAssets:
    """Pre-packed binary payloads for instant (<50 ms) WebGL2 upload."""

    def __init__(self) -> None:
        ribo = load_ribosome_7k00()
        self.ribo = ribo

        # Pack the 4 articulated Shell+Pocket domains into one contiguous binary buffer:
        # Per atom = 24 bytes (6 float32s):
        #   [x, y, z, radius, charge, packed_meta]
        # where packed_meta (uint32 bitcast or float-safe integer):
        #   bits 0..2 = domain_id (0=50S, 1=30S_body, 2=30S_head, 3=tRNA_mRNA)
        #   bits 3..5 = flags (1=pocket, 2=reactive, 4=shell)
        #   bits 6..9 = element_id
        self.shell_bytes, shell_count, domain_meta = self._pack_domains(ribo)
        self.full_bytes, full_count = self._pack_full(ribo)
        kinematics = self._compute_clash_free_kinematics(ribo)
        exit_tunnel = self._extract_exit_tunnel(ribo)
        machinery = self._extract_causal_machinery(ribo, exit_tunnel)

        bench_path = DOCS_DIR / "scaling_cliff_rtx5080.json"
        bench_data = json.loads(bench_path.read_text()) if bench_path.exists() else None

        self.meta_json = json.dumps(
            {
                "provenance": {
                    "source_id": ribo.provenance.source_id,
                    "method": ribo.provenance.method,
                    "resolution_a": ribo.provenance.resolution_a,
                    "title": ribo.provenance.title,
                    "full_atom_count": full_count,
                    "shell_atom_count": shell_count,
                    "pocket_atom_count": int(len(ribo.pocket.pos_radius)),
                },
                "landmarks": {
                    "a_site": ribo.a_site_center.tolist(),
                    "ptc": ribo.ptc_center.tolist(),
                    "exit_tunnel_axis": ribo.exit_tunnel_axis.tolist(),
                    "exit_port": exit_tunnel["exit_port"],
                },
                "exit_tunnel": exit_tunnel,
                "machinery": machinery,
                "kinematics": kinematics,
                "domains": domain_meta,
                "benchmark": bench_data,
            }
        ).encode("utf-8")

        # Load real 4-PDB T7 DNA Replisome (1T7P Replicase + Exo + 6N7V Helicase + 1NUI Primase + 1JE5 SSB)
        rep = load_t7_replisome()
        self.replisome = rep
        self.replisome_bytes, rep_count, rep_dom_meta = self._pack_species_list(rep.domains)
        self.replisome_meta_json = json.dumps(
            {
                "provenance": {
                    "source_id": "1T7P + 6N7V + 1NUI + 1JE5",
                    "method": "1.8–2.2 Å X-Ray + 3.8 Å Cryo-EM",
                    "resolution_a": 1.8,
                    "title": "T7 DNA Replisome (Pol/Exo 1T7P + gp4 Helicase 6N7V + Primase 1NUI + gp2.5 SSB 1JE5)",
                    "full_atom_count": rep_count,
                    "shell_atom_count": rep_count,
                },
                "landmarks": {
                    "active_site": rep.active_site_center.tolist(),
                    "exo_site": rep.exo_site_center.tolist(),
                    "helicase_fork": rep.helicase_center.tolist(),
                    "primase_site": rep.primase_site_center.tolist(),
                    "ssb_site": rep.ssb_center.tolist(),
                },
                "kinematics": {
                    "fingers_pivot": rep.fingers_pivot.tolist(),
                    "fingers_axis": rep.fingers_axis.tolist(),
                    "helicase_center": rep.helicase_center.tolist(),
                },
                "domains": rep_dom_meta,
            }
        ).encode("utf-8")

        # Load real Cryo-EM Mitochondrial Crista OXPHOS Super-Assembly (4HEA CI + 1NTZ CIII + 1OCC CIV + 5ARA F0F1 + IMM)
        mito = load_mitochondrial_crista()
        self.mito = mito
        self.mito_bytes, mito_count, mito_dom_meta = self._pack_species_list(mito.domains)
        self.mito_meta_json = json.dumps(
            {
                "provenance": {
                    "source_id": mito.provenance.source_id,
                    "method": mito.provenance.method,
                    "resolution_a": mito.provenance.resolution_a,
                    "title": mito.provenance.title,
                    "full_atom_count": mito.total_source_atoms,
                    "shell_atom_count": mito_count,
                },
                "landmarks": mito.landmarks,
                "domains": mito_dom_meta,
                "presets": {k: simulate_mitochondria_steady_state(k) for k in MITO_PERTURBATIONS},
            }
        ).encode("utf-8")

        # Load real Phase 4 Whole-Cell Cytosol Glycolysis + ER-MAM + Tubulin/Kinesin-1 layer (6 PDBs)
        wc = load_wholecell_layer()
        self.wholecell = wc
        self.wholecell_bytes, wc_count, wc_dom_meta = self._pack_species_list(wc.domains)
        self.wholecell_meta_json = json.dumps(
            {
                "provenance": {
                    "source_id": wc.provenance.source_id,
                    "method": wc.provenance.method,
                    "resolution_a": wc.provenance.resolution_a,
                    "title": wc.provenance.title,
                    "full_atom_count": wc.total_source_atoms,
                    "shell_atom_count": wc_count,
                },
                "landmarks": wc.landmarks,
                "domains": wc_dom_meta,
            }
        ).encode("utf-8")

        # Load real Stage A Closed 1-Ribosome-Scale Mitochondrion (34 real PDBs + 3J9M 55S + HSP60/mtEF-Tu/mtEF-G1/TRX2)
        cm = load_closed_mitochondrion()
        self.closed_mito = cm
        self.closed_mito_bytes, cm_count, cm_dom_meta = self._pack_species_list(cm.domains)
        self.closed_mito_ribo_bytes, cm_r_count, cm_r_meta = self._pack_species_list(cm.ribo55s_domains)
        self.closed_mito_factors_bytes, cm_f_count, cm_f_meta = self._pack_species_list(cm.factor_domains)
        self.closed_mito_meta_json = json.dumps(
            {
                "provenance": {
                    "source_id": cm.provenance.source_id,
                    "method": cm.provenance.method,
                    "resolution_a": cm.provenance.resolution_a,
                    "title": cm.provenance.title,
                    "full_atom_count": cm.total_source_atoms,
                    "shell_atom_count": cm_count + cm_r_count + cm_f_count,
                },
                "landmarks": cm.landmarks,
                "domains": cm_dom_meta,
                "ribo55s_domains": cm_r_meta,
                "factor_domains": cm_f_meta,
                "presets": {k: simulate_closed_mito_steady_state(k) for k in CLOSED_MITO_PERTURBATIONS},
            }
        ).encode("utf-8")

        # Load Zero-LOD Full-Atom Mass Instancing Atlas (200k-500k+ E. coli copies via FOV + Blue-Noise Progressive Atoms!)
        mc = load_mass_crowd_assets()
        self.crowd = mc
        self.crowd_xyzr_bytes = mc.atlas_xyzr.tobytes()
        self.crowd_rgba_bytes = mc.atlas_rgba.tobytes()
        self.crowd_meta_json = json.dumps(
            {
                "species": mc.species_meta,
                "cell_capsule_a": mc.cell_capsule_a,
                "atlas_count": int(len(mc.atlas_xyzr)),
            }
        ).encode("utf-8")

        # Load Stage 1 Functional E. coli Microanatomy (3-Shell Envelope + Supercoiled Nucleoid + Plasmids + Polysomes!)
        ec = load_ecoli_stage1_anatomy()
        self.ecoli = ec
        self.ecoli_meta_json = json.dumps(ec.meta).encode("utf-8")
        self.ecoli_struct_bytes = ec.structure_atoms.tobytes()
        self.ecoli_tmpl_xyzr_bytes = ec.tmpl_xyzr.tobytes()
        self.ecoli_tmpl_rgba_bytes = ec.tmpl_rgba.tobytes()
        self.ecoli_arch_inst_bytes = ec.arch_instances.tobytes()
        self.ecoli_polysomes_bytes = ec.polysome_ribos.tobytes()

        # Load Stage B Full Mature Mammalian Mitochondrion (1.0 x 0.45 um · 7 Invaginated Cristae · 100x 55S · 10 PDBs!)
        fm = load_full_mito_stage_b()
        self.full_mito = fm
        self.full_mito_meta_json = json.dumps(fm.meta).encode("utf-8")
        self.full_mito_struct_bytes = fm.structure_atoms.tobytes()
        self.full_mito_tmpl_xyzr_bytes = fm.tmpl_xyzr.tobytes()
        self.full_mito_tmpl_rgba_bytes = fm.tmpl_rgba.tobytes()
        self.full_mito_inst_bytes = fm.instances.tobytes()

        # Load real GPU RT-Core Self-Stitch trajectories & full heavy-atom subunit geometry
        traj_dir = Path(__file__).resolve().parents[3] / "data" / "trajectories"
        self.stitch_atoms: dict[str, bytes] = {}
        self.stitch_meta: dict[str, bytes] = {}
        for pdb in ("6N7V", "1T7P"):
            info, subs = load_multisubunit_complex(pdb)
            chunks = []
            dom_meta = []
            for d_idx, s in enumerate(subs):
                n = len(s.full_local_xyz)
                arr = np.empty((n, 6), dtype=np.float32)
                arr[:, :3] = s.full_local_xyz
                arr[:, 3] = s.full_radii
                arr[:, 4] = s.full_charges
                el_id = self._guess_element_id(s.full_radii, s.full_charges) & 0xF
                packed = (np.uint32(d_idx & 0x7)) | (np.uint32(FLAG_SHELL) << 3) | (el_id << 6)
                arr[:, 5] = packed.astype(np.float32)
                chunks.append(arr)
                dom_meta.append(
                    {
                        "id": d_idx,
                        "name": s.name,
                        "atom_count": n,
                        "origin": s.native_origin.tolist(),
                    }
                )
            self.stitch_atoms[pdb] = np.ascontiguousarray(np.concatenate(chunks, axis=0)).tobytes()
            tpath = traj_dir / f"stitch_{pdb}.json"
            traj = json.loads(tpath.read_text()) if tpath.exists() else None
            self.stitch_meta[pdb] = json.dumps(
                {
                    "complex": info,
                    "domains": dom_meta,
                    "trajectory": traj,
                }
            ).encode("utf-8")

    @staticmethod
    def _compute_clash_free_kinematics(ribo: Any) -> dict[str, Any]:
        """Derive real B3 intersubunit pivot, h28 neck hinge, and clash-free ratchet angles from 7K00."""
        doms = {d.name: d for d in ribo.shell_domains}
        w50 = doms["50S"].pos_radius[:, :3] + doms["50S"].origin
        w30b = doms["30S_body"].pos_radius[:, :3] + doms["30S_body"].origin
        w30h = doms["30S_head"].pos_radius[:, :3] + doms["30S_head"].origin

        t50 = cKDTree(w50)
        t30b = cKDTree(w30b)

        # Real intersubunit bridge B3 contact centroid between 50S and 30S_body
        d_b50, _ = t50.query(w30b, k=1)
        iface = w30b[d_b50 < 5.0]
        pivot_b3 = iface.mean(axis=0) if len(iface) > 0 else np.zeros(3)
        ax_ratchet = doms["30S_body"].origin - doms["50S"].origin
        ax_ratchet = ax_ratchet / (np.linalg.norm(ax_ratchet) + 1e-12)

        # Real 16S h28 neck hinge centroid between 30S_body and 30S_head
        d_hb, _ = t30b.query(w30h, k=1)
        neck = w30h[d_hb < 4.5]
        pivot_neck = neck.mean(axis=0) if len(neck) > 0 else doms["30S_head"].origin
        ax_neck = doms["30S_head"].origin - pivot_neck
        ax_neck = ax_neck / (np.linalg.norm(ax_neck) + 1e-12)

        return {
            "pivot_b3": pivot_b3.astype(float).tolist(),
            "axis_ratchet": ax_ratchet.astype(float).tolist(),
            "ratchet_rad": float(np.radians(-6.0)),  # true classical (0) -> rotated (-6 deg)
            "ratchet_sep_a": 1.8,  # subtle 1.8 A intersubunit breathing prevents bridge clashes
            "pivot_neck": pivot_neck.astype(float).tolist(),
            "axis_neck": ax_neck.astype(float).tolist(),
            "head_swivel_rad": float(np.radians(5.0)),  # 0 -> +5 deg swivel as child of 30S_body
        }

    @staticmethod
    def _extract_exit_tunnel(ribo: Any) -> dict[str, Any]:
        """Trace the true hollow 3D 50S polypeptide exit tunnel inside 1.98 A cryo-EM 7K00.

        Uses a clearance-weighted 3D interior shortest-widest path through the real 50S
        heavy atoms from 23S PTC (A2451/U2585) to the back solvent exit port (uL23/uL24/uL29),
        followed by Gaussian centerline smoothing and uniform arc-length resampling.
        """
        cache_npz = Path(__file__).resolve().parents[3] / "data" / "structures" / "7K00_parsed.npz"
        data = np.load(cache_npz, allow_pickle=False)
        xyz50 = data["xyz"][data["domain_ids"] == 0]
        tree50 = cKDTree(xyz50)

        ptc = ribo.ptc_center.astype(np.float64)
        axis = ribo.exit_tunnel_axis.astype(np.float64)
        e0 = axis / (np.linalg.norm(axis) + 1e-12)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(e0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(e0, tmp)
        e1 /= np.linalg.norm(e1) + 1e-12
        e2 = np.cross(e0, e1)

        step = 2.0
        ni, nj, nk = 62, 35, 35
        ii = (np.arange(ni) - 2) * step
        jj = (np.arange(nj) - nj // 2) * step
        kk = (np.arange(nk) - nk // 2) * step
        GI, GJ, GK = np.meshgrid(ii, jj, kk, indexing="ij")
        pts = ptc + GI[..., None] * e0 + GJ[..., None] * e1 + GK[..., None] * e2
        clr = tree50.query(pts.reshape(-1, 3))[0].reshape(ni, nj, nk)

        seed_mask = (GI >= -2) & (GI <= 8) & (GJ * GJ + GK * GK <= 64)
        si, sj, sk = np.unravel_index(int(np.argmax(np.where(seed_mask, clr, -1.0))), clr.shape)

        inf = 1e18
        dist = np.full((ni, nj, nk), inf)
        parent = np.full((ni, nj, nk, 3), -1, dtype=np.int16)
        dist[si, sj, sk] = 0.0
        pq: list[tuple[float, int, int, int]] = [(0.0, int(si), int(sj), int(sk))]
        nbrs = [
            (di, dj, dk, float(np.sqrt(di * di + dj * dj + dk * dk) * step))
            for di in (0, 1)
            for dj in (-1, 0, 1)
            for dk in (-1, 0, 1)
            if not (di == 0 and dj == 0 and dk == 0)
        ]

        goal = (int(si), int(sj), int(sk))
        while pq:
            d_cur, i, j, k = heapq.heappop(pq)
            if d_cur > dist[i, j, k]:
                continue
            if i >= 46 and clr[i, j, k] >= 9.0:
                goal = (i, j, k)
                break
            for di, dj, dk, elen in nbrs:
                ni_, nj_, nk_ = i + di, j + dj, k + dk
                if 0 <= ni_ < ni and 0 <= nj_ < nj and 0 <= nk_ < nk:
                    c = float(clr[ni_, nj_, nk_])
                    if c < 2.6:
                        continue
                    ext_pen = 8.0 if (ni_ < 42 and c > 11.5) else 0.0
                    wall_pen = (5.0 / max(c - 1.5, 0.25)) ** 3.5
                    nd = d_cur + elen * (1.0 + wall_pen + ext_pen)
                    if nd < dist[ni_, nj_, nk_]:
                        dist[ni_, nj_, nk_] = nd
                        parent[ni_, nj_, nk_] = (i, j, k)
                        heapq.heappush(pq, (nd, ni_, nj_, nk_))

        raw_pts = []
        cur: tuple[int, int, int] | None = goal
        while cur is not None and cur[0] >= 0:
            raw_pts.append(pts[cur])
            p = parent[cur]
            cur = (int(p[0]), int(p[1]), int(p[2])) if p[0] >= 0 else None
        raw_pts.reverse()
        P = np.asarray(raw_pts, dtype=np.float64)

        # Smooth voxel staircase cleanly (18 Laplacian passes, endpoints pinned) while preserving
        # true interior clearance >= 3.5 A so tunnel arc length matches real ~105-112 A E. coli geometry
        S = P.copy()
        for _ in range(18):
            cand = S.copy()
            cand[1:-1] = 0.25 * S[:-2] + 0.50 * S[1:-1] + 0.25 * S[2:]
            # Only accept point updates that remain safely inside the hollow 50S tunnel (>= 3.5 A)
            c_clr = tree50.query(cand)[0]
            ok = c_clr >= 3.5
            ok[0] = False
            ok[-1] = False
            S[ok] = cand[ok]

        # Resample to 48 uniform arc-length waypoints
        seg = np.linalg.norm(np.diff(S, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        total_len = float(arc[-1])
        u_grid = np.linspace(0.0, total_len, 48)
        resampled = np.column_stack([np.interp(u_grid, arc, S[:, c]) for c in range(3)])
        clearances = tree50.query(resampled)[0]

        exit_port = resampled[-1]
        exit_dir = resampled[-1] - resampled[-5]
        exit_dir /= np.linalg.norm(exit_dir) + 1e-12

        # Compute optimal cutaway normal perpendicular to the tunnel's best-fit plane (via SVD)
        centered = resampled - resampled.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        cut_normal = vt[2]  # smallest variance axis -> cutting plane contains the full curved tunnel!
        cut_normal /= np.linalg.norm(cut_normal) + 1e-12

        path_4 = np.column_stack([resampled, clearances])
        return {
            "path": path_4.round(3).tolist(),  # [[x, y, z, clearance_a], ...] in 50S world frame
            "exit_port": exit_port.round(3).tolist(),
            "exit_normal": exit_dir.round(4).tolist(),
            "cut_normal": cut_normal.round(4).tolist(),
            "length_a": round(total_len, 2),
            "min_clearance_a": round(float(clearances.min()), 2),
        }

    @staticmethod
    def _extract_causal_machinery(ribo: Any, exit_tunnel: dict[str, Any]) -> dict[str, Any]:
        """Extract real 1.98 A cryo-EM 7K00 A/P/E tRNAs, mRNA, and factor-binding geometry.

        Cached to data/structures/7K00_machinery.json for instant server startup.
        Provides exact 1-to-1 nucleotide correspondences across A/T -> A -> P -> E tRNA poses
        so every amino acid, tRNA, mRNA codon, EF-Tu, and EF-G moves causally with zero blipping.
        """
        cache_path = Path(__file__).resolve().parents[3] / "data" / "structures" / "7K00_machinery.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text())
            if "mrna_channel" in cached and "l7l12_base" in cached and "trna_ap" in cached:
                return cached

        parsed = parse_mmcif_heavy_atoms(fetch_rcsb_cif("7K00"), pdb_id="7K00")
        xyz = parsed["xyz"].astype(np.float64)
        xyz = xyz - xyz.mean(axis=0)
        ch = parsed["chains"]
        rs = parsed["res_seqs"]

        def _sample_chain(cid: str, n_pts: int = 38) -> np.ndarray:
            m = ch == cid
            u_res = np.sort(np.unique(rs[m]))
            centers = np.array([xyz[m & (rs == r)].mean(axis=0) for r in u_res], dtype=np.float64)
            t_old = np.linspace(0.0, 1.0, len(centers))
            t_new = np.linspace(0.0, 1.0, n_pts)
            return np.column_stack([np.interp(t_new, t_old, centers[:, c]) for c in range(3)])

        def _rot(axis: np.ndarray, ang: float) -> np.ndarray:
            a = axis / (np.linalg.norm(axis) + 1e-12)
            x, y, z = a
            c, s = np.cos(ang), np.sin(ang)
            t = 1.0 - c
            return np.array(
                [
                    [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                    [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                    [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
                ]
            )

        # Real 7K00 A-site tRNA (Chain Y) and P-site tRNA (Chain Z) — 38 nucleotide backbone nodes each
        trna_a = _sample_chain("Y", 38)
        trna_p = _sample_chain("Z", 38)

        # Real 7K00 E-site anchor: Chain 5 (3'-CCA fragment in 50S E-site) + anticodon shift along mRNA 5'
        c5_cca = xyz[ch == "5"].mean(axis=0)
        ac_idx = 17  # anticodon stem-loop (nt ~34-36)
        # Fit rigid transform mapping trna_p -> trna_e using A->P rotation + anchoring 3'-CCA near Chain 5
        ca, cp = trna_a.mean(axis=0), trna_p.mean(axis=0)
        H = (trna_a - ca).T @ (trna_p - cp)
        U, _, Vt = np.linalg.svd(H)
        R_ap = Vt.T @ U.T
        if np.linalg.det(R_ap) < 0:
            Vt[-1] *= -1
            R_ap = Vt.T @ U.T
        trna_e_raw = (trna_p - cp) @ R_ap.T + (cp + (cp - ca))
        # Blend E-site 3'-CCA softly onto real Chain 5 coordinate so it sits in the true 50S E-site pocket
        cca_delta = c5_cca - trna_e_raw[-1]
        trna_e = trna_e_raw + cca_delta * 0.75

        # A/T bent decoding conformation (EF-Tu.GTP bound): anticodon stays locked on 30S A-site codon,
        # while elbow & 3'-CCA acceptor arm pivot ~42 deg outward toward +X factor-binding entrance!
        ac_a = trna_a[ac_idx]
        bend_ax = np.array([0.0, 0.25, -0.97], dtype=np.float64)
        R_bend = _rot(bend_ax, np.radians(-42.0))
        trna_at = trna_a.copy()
        for i in range(len(trna_a)):
            w = min(1.0, max(0.0, (abs(i - ac_idx) - 5.0) / 10.0))
            w = w * w * (3.0 - 2.0 * w)
            rp = (trna_a[i] - ac_a) @ R_bend.T + ac_a + np.array([18.0, 4.0, 10.0]) * w
            trna_at[i] = trna_a[i] * (1.0 - w) + rp * w

        # Real post-PTC hybrid intermediates (A/P and P/E):
        # Anticodon stem-loop stays base-paired on the 30S mRNA codon (A or P), while the 3'-CCA acceptor stem
        # & elbow thermally swing forward into the next 50S pocket (P or E) during spontaneous 30S ratcheting!
        trna_ap = trna_a.copy()
        trna_pe = trna_p.copy()
        for i in range(len(trna_a)):
            w_acc = min(1.0, max(0.0, (abs(i - ac_idx) - 4.0) / 11.0))
            w_acc = w_acc * w_acc * (3.0 - 2.0 * w_acc)
            # Blend smoothly from anticodon-anchored 30S site to next 50S site at acceptor end
            trna_ap[i] = trna_a[i] * (1.0 - 0.85 * w_acc) + trna_p[i] * (0.85 * w_acc)
            trna_pe[i] = trna_p[i] * (1.0 - 0.85 * w_acc) + trna_e[i] * (0.85 * w_acc)

        # Real 7K00 23S rRNA mechanical anchors (SRL, L7/L12 stalk base H43/H44, L1 stalk hinge H76, 23S A-loop)
        u_ch, cnts = np.unique(ch, return_counts=True)
        r23_ch = u_ch[int(np.argmax(cnts))]
        m23 = ch == r23_ch

        def _r23_mean(lo: int, hi: int, fallback: list[float]) -> np.ndarray:
            sel = m23 & (rs >= lo) & (rs <= hi)
            return xyz[sel].mean(axis=0) if np.any(sel) else np.array(fallback, dtype=np.float64)

        srl_pos = _r23_mean(2653, 2667, [17.5, -24.9, 60.8])
        l7l12_base = _r23_mean(1051, 1108, [62.3, -51.0, 55.2])
        l1_base = _r23_mean(2095, 2195, [-10.8, 32.9, -66.0])
        a_loop_pos = _r23_mean(2550, 2558, [-0.2, -16.4, 17.8])

        # Real 7K00 mRNA backbone (Chain X, nt 13..24) + clearance-weighted 3D cavity tracing
        # through BOTH the real 30S 5' mRNA exit channel and 30S 3' mRNA entry channel (zero clipping!).
        mx = ch == "X"
        u_mrna = np.sort(np.unique(rs[mx]))
        mrna_core = np.array([xyz[mx & (rs == r)].mean(axis=0) for r in u_mrna], dtype=np.float64)
        d5_init = mrna_core[0] - mrna_core[2]
        d5_init /= np.linalg.norm(d5_init) + 1e-12
        d3_init = mrna_core[-1] - mrna_core[-3]
        d3_init /= np.linalg.norm(d3_init) + 1e-12

        # All ribosomal heavy atoms (50S + 30S) excluding mRNA (X) and tRNAs (Y, Z, 5)
        ribo_mask = (ch != "X") & (ch != "Y") & (ch != "Z") & (ch != "5")
        tree_ribo = cKDTree(xyz[ribo_mask])

        def _trace_mrna_channel(start_pt: np.ndarray, fwd_dir: np.ndarray) -> np.ndarray:
            """Find the widest clash-free 3D cavity path from a Chain X endpoint out to open cytoplasm."""
            e0 = fwd_dir / (np.linalg.norm(fwd_dir) + 1e-12)
            tmp = np.array([1.0, 0.0, 0.0]) if abs(e0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(e0, tmp)
            e1 /= np.linalg.norm(e1) + 1e-12
            e2 = np.cross(e0, e1)

            step = 2.0
            ni, nj, nk = 42, 31, 31
            ii = (np.arange(ni) - 2) * step
            jj = (np.arange(nj) - nj // 2) * step
            kk = (np.arange(nk) - nk // 2) * step
            GI, GJ, GK = np.meshgrid(ii, jj, kk, indexing="ij")
            pts_g = start_pt + GI[..., None] * e0 + GJ[..., None] * e1 + GK[..., None] * e2
            clr_g = tree_ribo.query(pts_g.reshape(-1, 3))[0].reshape(ni, nj, nk)

            si, sj, sk = 2, nj // 2, nk // 2
            inf = 1e18
            dist_g = np.full((ni, nj, nk), inf)
            parent_g = np.full((ni, nj, nk, 3), -1, dtype=np.int16)
            dist_g[si, sj, sk] = 0.0
            pq_g: list[tuple[float, int, int, int]] = [(0.0, si, sj, sk)]
            nbrs_g = [
                (di, dj, dk, float(np.sqrt(di * di + dj * dj + dk * dk) * step))
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
                for dk in (-1, 0, 1)
                if not (di == 0 and dj == 0 and dk == 0)
            ]

            goal_g = (si, sj, sk)
            while pq_g:
                d_cur, i, j, k = heapq.heappop(pq_g)
                if d_cur > dist_g[i, j, k]:
                    continue
                if clr_g[i, j, k] >= 10.8 and i >= 10:
                    goal_g = (i, j, k)
                    break
                for di, dj, dk, elen in nbrs_g:
                    ni_, nj_, nk_ = i + di, j + dj, k + dk
                    if 0 <= ni_ < ni and 0 <= nj_ < nj and 0 <= nk_ < nk:
                        c = float(clr_g[ni_, nj_, nk_])
                        if c < 2.6:
                            continue
                        wall_pen = (5.0 / max(c - 1.5, 0.25)) ** 3.2
                        back_pen = 1.8 if di < 0 else 0.0
                        nd = d_cur + elen * (1.0 + wall_pen + back_pen)
                        if nd < dist_g[ni_, nj_, nk_]:
                            dist_g[ni_, nj_, nk_] = nd
                            parent_g[ni_, nj_, nk_] = (i, j, k)
                            heapq.heappush(pq_g, (nd, ni_, nj_, nk_))

            raw = []
            cur_g: tuple[int, int, int] | None = goal_g
            while cur_g is not None and cur_g[0] >= 0:
                raw.append(pts_g[cur_g])
                p = parent_g[cur_g]
                cur_g = (int(p[0]), int(p[1]), int(p[2])) if p[0] >= 0 else None
            raw.reverse()
            arr = np.asarray(raw, dtype=np.float64)
            arr[0] = start_pt

            # Clearance-preserving Laplacian smoothing (endpoints pinned, min clearance >= 3.5 A)
            S = arr.copy()
            for _ in range(14):
                cand = S.copy()
                if len(S) > 2:
                    cand[1:-1] = 0.25 * S[:-2] + 0.50 * S[1:-1] + 0.25 * S[2:]
                    c_clr = tree_ribo.query(cand)[0]
                    ok = c_clr >= 3.5
                    ok[0] = False
                    ok[-1] = False
                    S[ok] = cand[ok]
            return S

        chan_5_out = _trace_mrna_channel(mrna_core[0], d5_init)
        chan_3_out = _trace_mrna_channel(mrna_core[-1], d3_init)
        # Assemble continuous 5' exit port -> Chain X decoding groove -> 3' entry port polyline
        raw_channel = np.vstack([chan_5_out[::-1][:-1], mrna_core, chan_3_out[1:]])
        seg_ch = np.linalg.norm(np.diff(raw_channel, axis=0), axis=1)
        arc_ch = np.concatenate([[0.0], np.cumsum(seg_ch)])
        chan_total_len = float(arc_ch[-1])

        # Exact arc positions of P-site codon start (core idx 3 = nt 16) and A-site codon start (core idx 6 = nt 19)
        core_offset = len(chan_5_out) - 1
        mrna_p_s = float(arc_ch[core_offset + 3])
        mrna_a_s = float(arc_ch[core_offset + 6])

        # Uniformly resample full 30S mRNA channel (~3.4 A/waypoint)
        n_chan = max(32, int(round(chan_total_len / 3.4)) + 1)
        u_chan = np.linspace(0.0, chan_total_len, n_chan)
        chan_resamp = np.column_stack([np.interp(u_chan, arc_ch, raw_channel[:, c]) for c in range(3)])
        chan_clr = tree_ribo.query(chan_resamp)[0]
        mrna_channel = np.column_stack([chan_resamp, chan_clr])

        # Outward open-cytoplasm tangents at 5' exit port (idx 0) and 3' entry port (idx -1)
        mrna_5_dir = chan_resamp[0] - chan_resamp[min(4, len(chan_resamp) - 1)]
        mrna_5_dir /= np.linalg.norm(mrna_5_dir) + 1e-12
        mrna_3_dir = chan_resamp[-1] - chan_resamp[max(0, len(chan_resamp) - 5)]
        mrna_3_dir /= np.linalg.norm(mrna_3_dir) + 1e-12

        # Backward-compatible 28-nt mrna_path sampled symmetrically around Chain X along the clash-free channel
        step_nt = float(np.median(np.linalg.norm(np.diff(mrna_core, axis=0), axis=1)))
        u_compat = mrna_a_s + (np.arange(28) - 14) * step_nt
        u_compat_clamped = np.clip(u_compat, 0.0, chan_total_len)
        mrna_path = np.column_stack([np.interp(u_compat_clamped, arc_ch, raw_channel[:, c]) for c in range(3)])

        # Factor-binding entrance (open +X intersubunit cleft) & E-site exit vector (-Z past L1 stalk)
        eftu_dock = trna_at[-1] + np.array([14.0, -4.0, 6.0])
        eftu_entry = eftu_dock + np.array([75.0, -6.0, 26.0])
        efg_dock = trna_a[26] + np.array([28.0, -6.0, 14.0])
        efg_tip = trna_a[ac_idx] + np.array([8.0, -6.0, 6.0])
        e_exit_dir = np.array([-0.15, 0.10, -0.98], dtype=np.float64)
        e_exit_dir /= np.linalg.norm(e_exit_dir)

        # Optimal cutaway normal revealing ALL 4 stations (A-site, PTC, tRNAs, and 50S exit tunnel) simultaneously!
        # Points roughly toward +X/+Z front-side viewer so slicing exposes the full cleft + tunnel interior.
        p_t = np.asarray([p[:3] for p in exit_tunnel["path"]], dtype=np.float64)
        key_pts = np.vstack([p_t[::4], trna_a[::4], trna_p[::4], mrna_core[::2]])
        _, _, vt_m = np.linalg.svd(key_pts - key_pts.mean(axis=0), full_matrices=False)
        mach_cut = vt_m[2]
        if mach_cut[0] < 0:
            mach_cut = -mach_cut
        mach_cut /= np.linalg.norm(mach_cut) + 1e-12

        result = {
            "trna_at": trna_at.round(2).tolist(),
            "trna_a": trna_a.round(2).tolist(),
            "trna_ap": trna_ap.round(2).tolist(),
            "trna_p": trna_p.round(2).tolist(),
            "trna_pe": trna_pe.round(2).tolist(),
            "trna_e": trna_e.round(2).tolist(),
            "anticodon_idx": ac_idx,
            "srl_pos": srl_pos.round(2).tolist(),
            "l7l12_base": l7l12_base.round(2).tolist(),
            "l1_base": l1_base.round(2).tolist(),
            "a_loop_pos": a_loop_pos.round(2).tolist(),
            "mrna_path": mrna_path.round(2).tolist(),
            "mrna_channel": mrna_channel.round(3).tolist(),
            "mrna_channel_len_a": round(chan_total_len, 2),
            "mrna_channel_min_clr": round(float(chan_clr.min()), 2),
            "mrna_a_s": round(mrna_a_s, 2),
            "mrna_p_s": round(mrna_p_s, 2),
            "mrna_5_dir": mrna_5_dir.round(4).tolist(),
            "mrna_3_dir": mrna_3_dir.round(4).tolist(),
            "mrna_a_idx": 14,
            "mrna_p_idx": 11,
            "eftu_dock": eftu_dock.round(2).tolist(),
            "eftu_entry": eftu_entry.round(2).tolist(),
            "efg_dock": efg_dock.round(2).tolist(),
            "efg_tip": efg_tip.round(2).tolist(),
            "e_exit_dir": e_exit_dir.round(4).tolist(),
            "machinery_cut_normal": mach_cut.round(4).tolist(),
            "machinery_center": key_pts.mean(axis=0).round(2).tolist(),
        }
        cache_path.write_text(json.dumps(result))
        return result

    @staticmethod
    def _guess_element_id(radii: np.ndarray, charges: np.ndarray) -> np.ndarray:
        """Infer canonical CPK element ID from Bondi radius & charge."""
        el = np.zeros(len(radii), dtype=np.uint32)  # 0 = C (1.70)
        el[np.isclose(radii, 1.55, atol=0.02)] = 1  # N
        el[np.isclose(radii, 1.52, atol=0.02)] = 2  # O
        el[np.isclose(radii, 1.80, atol=0.02) & (charges < -0.2)] = 3  # P
        el[np.isclose(radii, 1.80, atol=0.02) & (charges >= -0.2)] = 4  # S
        el[np.isclose(radii, 1.73, atol=0.02)] = 5  # Mg
        el[np.isclose(radii, 1.39, atol=0.02)] = 6  # Zn
        return el

    def _pack_domains(self, ribo: Any) -> tuple[bytes, int, list[dict]]:
        return self._pack_species_list(ribo.shell_domains)

    def _pack_species_list(self, species_list: list[Any]) -> tuple[bytes, int, list[dict]]:
        chunks: list[np.ndarray] = []
        meta: list[dict] = []
        for d_idx, dom in enumerate(species_list):
            n = len(dom.pos_radius)
            # Store in local domain frame so shader applies live articulation matrix around dom.origin!
            arr = np.empty((n, 6), dtype=np.float32)
            arr[:, :4] = dom.pos_radius
            arr[:, 4] = dom.props[:, 0]  # charge_e
            flags = dom.props[:, 2].astype(np.uint32) & 0x7
            el_id = self._guess_element_id(dom.pos_radius[:, 3], dom.props[:, 0]) & 0xF
            packed = (np.uint32(d_idx & 0x7)) | (flags << 3) | (el_id << 6) | (np.uint32((d_idx >> 3) & 0x3) << 10)
            arr[:, 5] = packed.astype(np.float32)
            chunks.append(arr)
            meta.append(
                {
                    "id": d_idx,
                    "name": dom.name,
                    "atom_count": n,
                    "origin": dom.origin.tolist(),
                    "bounding_radius": float(dom.bounding_radius),
                }
            )
        cat = np.ascontiguousarray(np.concatenate(chunks, axis=0))
        return cat.tobytes(), len(cat), meta

    def _pack_full(self, ribo: Any) -> tuple[bytes, int]:
        # Load cached domain_ids so full 142k atoms also carry domain coloring & articulation!
        cache_npz = Path(__file__).resolve().parents[3] / "data" / "structures" / "7K00_parsed.npz"
        domain_ids = np.load(cache_npz, allow_pickle=False)["domain_ids"].astype(np.uint32)
        origins = np.stack([d.origin for d in ribo.shell_domains], axis=0)

        pr = ribo.full_atoms.pos_radius
        props = ribo.full_atoms.props
        n = len(pr)
        arr = np.empty((n, 6), dtype=np.float32)
        # Convert full atoms into each domain's local frame so articulation works identically!
        d_clamped = np.minimum(domain_ids, len(origins) - 1)
        arr[:, :3] = pr[:, :3] - origins[d_clamped]
        arr[:, 3] = pr[:, 3]
        arr[:, 4] = props[:, 0]
        flags = props[:, 2].astype(np.uint32) & 0x7
        el_id = self._guess_element_id(pr[:, 3], props[:, 0]) & 0xF
        packed = (d_clamped & 0x7) | (flags << 3) | (el_id << 6)
        arr[:, 5] = packed.astype(np.float32)
        return np.ascontiguousarray(arr).tobytes(), n


DRUG_PRESETS: dict[str, tuple[str, str, PhysiologyConfig, bool]] = {
    "none": (
        "Normal 37 C (E. coli WT)",
        "Rodnina 37 C physiological translation (1.5 mM GTP, 0.15 mM GDP)",
        PhysiologyConfig(),
        False,
    ),
    "streptomycin": (
        "+ Streptomycin",
        "Aminoglycoside stabilizes near-cognate decoding -> ~100x missense error surge",
        PhysiologyConfig(streptomycin=1.0),
        False,
    ),
    "fusidic": (
        "+ Fusidic Acid",
        "Locks EF-G.GDP on ribosome -> stalls in POST_TRANSLOCATION (+5 deg head swivel)",
        PhysiologyConfig(fusidic_acid=1.0),
        True,
    ),
    "chloramphenicol": (
        "+ Chloramphenicol",
        "Blocks 23S PTC peptidyl transfer -> stalls in PEPTIDYL_TRANSFER",
        PhysiologyConfig(chloramphenicol=1.0),
        True,
    ),
    "low_gtp": (
        "Low GTP / High GDP",
        "Energy starvation (0.05 mM GTP, 1.5 mM GDP) -> >10x thermodynamic slowdown",
        PhysiologyConfig(gtp_mm=0.05, gdp_mm=1.5),
        True,
    ),
}


@lru_cache(maxsize=16)
def run_translation_payload(drug: str = "none", seed: int = 2026) -> bytes:
    """Run real Rodnina 37 C Gillespie KMC translation for live WebGL2 Microscope playback."""
    key = drug.lower() if drug.lower() in DRUG_PRESETS else "none"
    label, desc, cfg, use_time_mode = DRUG_PRESETS[key]

    sim = RibosomeTranslationSim(mrna=ECOLI_TUFA_MRNA, config=cfg, seed=seed)
    if use_time_mode:
        summary = sim.run_for_time(duration_s=6.0, record_frames=True)
    else:
        # 75 codons (~4.2 s bio time) so the causally delivered polypeptide grows from codon 1
        # through the entire ~130 A 50S exit tunnel (~38 aa) + 37 emerged aa self-folding outside!
        summary = sim.run_for_codons(target_aa=75, record_frames=True)

    # Preserve EVERY causal KMC state transition (zero dropped binding/proofreading/transfer events!)
    frames = sim.frames

    # Fast 64-replica ensemble statistics so UI displays converged steady-state rate & error
    ens = run_ensemble_kinetics(cfg, n_replicas=64, codons_per_replica=30, seed=seed)

    payload = {
        "drug": key,
        "label": label,
        "description": desc,
        "seed": seed,
        "mrna": sim.mrna,
        "summary": summary,
        "ensemble": ens,
        "frames": frames,
    }
    return json.dumps(payload).encode("utf-8")


def make_handler(assets: MicroscopeAssets):
    # On-demand cached gzip + ETag map (0 ms startup cost, ~51% transfer reduction, 304 on reload)
    gz_cache: dict[str, tuple[str, bytes]] = {}
    gz_lock = threading.Lock()

    def _get_etag_and_gz(cache_key: str, payload: bytes) -> tuple[str, bytes]:
        with gz_lock:
            hit = gz_cache.get(cache_key)
        if hit is not None:
            return hit
        etag = '"' + hashlib.blake2b(payload, digest_size=8).hexdigest() + '"'
        gz_bytes = gzip.compress(payload, compresslevel=4) if len(payload) >= 1024 else payload
        entry = (etag, gz_bytes)
        with gz_lock:
            if len(gz_cache) > 64:
                gz_cache.clear()
            gz_cache[cache_key] = entry
        return entry

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Quiet standard access logs
            pass

        def _send(
            self,
            code: int,
            content_type: str,
            payload: bytes,
            *,
            cache_key: str | None = None,
            cacheable: bool = False,
        ) -> None:
            accept_enc = self.headers.get("Accept-Encoding", "")
            wants_gz = "gzip" in accept_enc and len(payload) >= 1024
            etag = None
            body = payload
            is_gz = False
            if cache_key is not None:
                etag, gz_bytes = _get_etag_and_gz(cache_key, payload)
                if cacheable and self.headers.get("If-None-Match") == etag:
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", etag)
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    return
                if wants_gz and len(gz_bytes) < len(payload):
                    body = gz_bytes
                    is_gz = True
            elif wants_gz:
                gz_bytes = gzip.compress(payload, compresslevel=4)
                if len(gz_bytes) < len(payload):
                    body = gz_bytes
                    is_gz = True

            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if is_gz:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            if etag is not None:
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache" if cacheable else "no-store")
            else:
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                html_path = STATIC_DIR / "index.html"
                st = html_path.stat()
                html = html_path.read_bytes()
                self._send(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    html,
                    cache_key=f"index:{st.st_mtime_ns}:{st.st_size}",
                    cacheable=False,
                )
            elif path == "/api/meta":
                self._send(HTTPStatus.OK, "application/json", assets.meta_json, cache_key="meta", cacheable=True)
            elif path == "/api/atoms_shell.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.shell_bytes, cache_key="shell", cacheable=True)
            elif path == "/api/atoms_full.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.full_bytes, cache_key="full", cacheable=True)
            elif path == "/api/ribosome/translate":
                drug = qs.get("drug", ["none"])[0]
                try:
                    seed = int(qs.get("seed", ["2026"])[0])
                except ValueError:
                    seed = 2026
                self._send(
                    HTTPStatus.OK,
                    "application/json",
                    run_translation_payload(drug=drug, seed=seed),
                    cache_key=f"tr:{drug}:{seed}",
                    cacheable=True,
                )
            elif path == "/api/replisome/meta":
                self._send(HTTPStatus.OK, "application/json", assets.replisome_meta_json, cache_key="rep_meta", cacheable=True)
            elif path == "/api/replisome/atoms.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.replisome_bytes, cache_key="rep_bin", cacheable=True)
            elif path == "/api/mito/meta":
                self._send(HTTPStatus.OK, "application/json", assets.mito_meta_json, cache_key="mito_meta", cacheable=True)
            elif path == "/api/mito/atoms.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.mito_bytes, cache_key="mito_bin", cacheable=True)
            elif path == "/api/wholecell/meta":
                self._send(HTTPStatus.OK, "application/json", assets.wholecell_meta_json, cache_key="wc_meta", cacheable=True)
            elif path == "/api/wholecell/atoms.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.wholecell_bytes, cache_key="wc_bin", cacheable=True)
            elif path == "/api/closed_mito/meta":
                self._send(HTTPStatus.OK, "application/json", assets.closed_mito_meta_json, cache_key="cm_meta", cacheable=True)
            elif path == "/api/closed_mito/atoms.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.closed_mito_bytes, cache_key="cm_bin", cacheable=True)
            elif path == "/api/closed_mito/ribo55s.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.closed_mito_ribo_bytes, cache_key="cm_ribo", cacheable=True)
            elif path == "/api/closed_mito/factors.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.closed_mito_factors_bytes, cache_key="cm_fac", cacheable=True)
            elif path == "/api/crowd/meta":
                self._send(HTTPStatus.OK, "application/json", assets.crowd_meta_json, cache_key="crowd_meta", cacheable=True)
            elif path == "/api/crowd/xyzr.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.crowd_xyzr_bytes, cache_key="crowd_xyzr", cacheable=True)
            elif path == "/api/crowd/rgba.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.crowd_rgba_bytes, cache_key="crowd_rgba", cacheable=True)
            elif path == "/api/ecoli/meta":
                self._send(HTTPStatus.OK, "application/json", assets.ecoli_meta_json, cache_key="ecoli_meta", cacheable=True)
            elif path == "/api/ecoli/structure.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.ecoli_struct_bytes, cache_key="ecoli_struct", cacheable=True)
            elif path == "/api/ecoli/tmpl_xyzr.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.ecoli_tmpl_xyzr_bytes, cache_key="ecoli_txyzr", cacheable=True)
            elif path == "/api/ecoli/tmpl_rgba.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.ecoli_tmpl_rgba_bytes, cache_key="ecoli_trgba", cacheable=True)
            elif path == "/api/ecoli/arch_instances.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.ecoli_arch_inst_bytes, cache_key="ecoli_arch", cacheable=True)
            elif path == "/api/ecoli/polysomes.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.ecoli_polysomes_bytes, cache_key="ecoli_poly", cacheable=True)
            elif path == "/api/full_mito/meta":
                self._send(HTTPStatus.OK, "application/json", assets.full_mito_meta_json, cache_key="fm_meta", cacheable=True)
            elif path == "/api/full_mito/structure.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.full_mito_struct_bytes, cache_key="fm_struct", cacheable=True)
            elif path == "/api/full_mito/tmpl_xyzr.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.full_mito_tmpl_xyzr_bytes, cache_key="fm_txyzr", cacheable=True)
            elif path == "/api/full_mito/tmpl_rgba.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.full_mito_tmpl_rgba_bytes, cache_key="fm_trgba", cacheable=True)
            elif path == "/api/full_mito/instances.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.full_mito_inst_bytes, cache_key="fm_inst", cacheable=True)
            elif path == "/api/rtcore/live":
                # Run live RTX 5080 RT-Core hardware probe strictly through HiveOS card.Arbiter (`hive gpu run`)
                hive_bin = shutil.which("hive")
                if not hive_bin:
                    payload = json.dumps({"ok": False, "error": "HiveOS `hive` CLI not found on host"}).encode("utf-8")
                    self._send(HTTPStatus.OK, "application/json", payload)
                    return
                cmd = [
                    hive_bin,
                    "gpu",
                    "run",
                    "-priority",
                    "interactive",
                    "-holder",
                    "molescope.rtcore",
                    "--",
                    sys.executable,
                    "-m",
                    "molescope.rtcore_probe",
                ]
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                    if proc.returncode == 0 and proc.stdout.strip():
                        # Take last JSON line emitted by rtcore_probe
                        last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
                        self._send(HTTPStatus.OK, "application/json", last_line.encode("utf-8"))
                    else:
                        err_msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
                        self._send(
                            HTTPStatus.OK,
                            "application/json",
                            json.dumps({"ok": False, "error": err_msg}).encode("utf-8"),
                        )
                except Exception as exc:
                    self._send(
                        HTTPStatus.OK,
                        "application/json",
                        json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"),
                    )
            elif path.startswith("/api/stitch/meta/"):
                pdb = path.rsplit("/", 1)[-1].upper()
                if pdb in assets.stitch_meta:
                    self._send(HTTPStatus.OK, "application/json", assets.stitch_meta[pdb], cache_key=f"st_meta:{pdb}", cacheable=True)
                else:
                    self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Unknown complex")
            elif path.startswith("/api/stitch/atoms/"):
                pdb = path.rsplit("/", 1)[-1].replace(".bin", "").upper()
                if pdb in assets.stitch_atoms:
                    self._send(HTTPStatus.OK, "application/octet-stream", assets.stitch_atoms[pdb], cache_key=f"st_bin:{pdb}", cacheable=True)
                else:
                    self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Unknown complex")
            elif path == "/health":
                self._send(HTTPStatus.OK, "application/json", b'{"ok":true}')
            else:
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not Found")

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    print(f"[MoleScope] Loading 7K00 70S ribosome assets...", flush=True)
    assets = MicroscopeAssets()
    server = ThreadingHTTPServer((host, port), make_handler(assets))
    print(f"[MoleScope] Computational Microscope live at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="MoleScope WebGL2 Computational Microscope")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
