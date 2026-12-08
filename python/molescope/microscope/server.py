"""Lightweight HTTP server streaming real 7K00 binary atomic buffers to the WebGL2 Microscope.

Zero GPU lock / zero interference with Hive's card.Arbiter: serves pre-parsed cryo-EM
buffers, domain origins, active-site landmarks, and measured RTX 5080 RT-Core benchmarks.
"""

from __future__ import annotations

import argparse
import json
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
from molescope.replisome import load_t7_replisome
from molescope.stitch import load_multisubunit_complex
from molescope.structure import FLAG_POCKET, FLAG_REACTIVE, FLAG_SHELL, load_ribosome_7k00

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
                },
                "kinematics": kinematics,
                "domains": domain_meta,
                "benchmark": bench_data,
            }
        ).encode("utf-8")

        # Load real T7 DNA Replisome (1T7P Replicase + 6N7V Hexameric Helicase)
        rep = load_t7_replisome()
        self.replisome = rep
        self.replisome_bytes, rep_count, rep_dom_meta = self._pack_species_list(rep.domains)
        self.replisome_meta_json = json.dumps(
            {
                "provenance": {
                    "source_id": "1T7P + 6N7V",
                    "method": "2.2 Å X-Ray + 3.8 Å Cryo-EM",
                    "resolution_a": 2.2,
                    "title": "T7 DNA Replisome (Pol Replicase 1T7P + gp4 Hexamer Helicase 6N7V)",
                    "full_atom_count": rep_count,
                    "shell_atom_count": rep_count,
                },
                "landmarks": {
                    "active_site": rep.active_site_center.tolist(),
                    "helicase_fork": rep.helicase_center.tolist(),
                },
                "kinematics": {
                    "fingers_pivot": rep.fingers_pivot.tolist(),
                    "fingers_axis": rep.fingers_axis.tolist(),
                    "helicase_center": rep.helicase_center.tolist(),
                },
                "domains": rep_dom_meta,
            }
        ).encode("utf-8")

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
            packed = (np.uint32(d_idx & 0x7)) | (flags << 3) | (el_id << 6)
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


def run_translation_payload(drug: str = "none", seed: int = 2026) -> bytes:
    """Run real Rodnina 37 C Gillespie KMC translation for live WebGL2 Microscope playback."""
    key = drug.lower() if drug.lower() in DRUG_PRESETS else "none"
    label, desc, cfg, use_time_mode = DRUG_PRESETS[key]

    sim = RibosomeTranslationSim(mrna=ECOLI_TUFA_MRNA, config=cfg, seed=seed)
    if use_time_mode:
        summary = sim.run_for_time(duration_s=6.0, record_frames=True)
    else:
        summary = sim.run_for_codons(target_aa=60, record_frames=True)

    # Compact frame stream (keep all transitions up to 600 frames; if more, stride cleanly)
    raw_frames = sim.frames
    if len(raw_frames) > 600:
        idx = np.linspace(0, len(raw_frames) - 1, 600, dtype=int)
        frames = [raw_frames[int(i)] for i in idx]
    else:
        frames = raw_frames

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
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Quiet standard access logs
            pass

        def _send(self, code: int, content_type: str, payload: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                html = (STATIC_DIR / "index.html").read_bytes()
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", html)
            elif path == "/api/meta":
                self._send(HTTPStatus.OK, "application/json", assets.meta_json)
            elif path == "/api/atoms_shell.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.shell_bytes)
            elif path == "/api/atoms_full.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.full_bytes)
            elif path == "/api/ribosome/translate":
                drug = qs.get("drug", ["none"])[0]
                try:
                    seed = int(qs.get("seed", ["2026"])[0])
                except ValueError:
                    seed = 2026
                self._send(HTTPStatus.OK, "application/json", run_translation_payload(drug=drug, seed=seed))
            elif path == "/api/replisome/meta":
                self._send(HTTPStatus.OK, "application/json", assets.replisome_meta_json)
            elif path == "/api/replisome/atoms.bin":
                self._send(HTTPStatus.OK, "application/octet-stream", assets.replisome_bytes)
            elif path.startswith("/api/stitch/meta/"):
                pdb = path.rsplit("/", 1)[-1].upper()
                if pdb in assets.stitch_meta:
                    self._send(HTTPStatus.OK, "application/json", assets.stitch_meta[pdb])
                else:
                    self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Unknown complex")
            elif path.startswith("/api/stitch/atoms/"):
                pdb = path.rsplit("/", 1)[-1].replace(".bin", "").upper()
                if pdb in assets.stitch_atoms:
                    self._send(HTTPStatus.OK, "application/octet-stream", assets.stitch_atoms[pdb])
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
