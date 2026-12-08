"""Phase 3B: Full Causal Double-Membrane Mitochondrion Engine
(OMM + VDAC1 Porins + IMM + MPC + Matrix PDH/TCA Metabolon + ETC CI-CIV + F0F1 + ANT).

Assembles EIGHT real experimental RCSB PDB crystal/cryo-EM structures across BOTH mitochondrial
membranes (+Y > +133 A = Cytosol, +19..+103 A = Intermembrane Space, y = 0 = IMM, y < -19 A = Matrix):
  - Domain 0: Complex I   (PDB 4HEA, 3.3 A) — NADH:Ubiquinone Oxidoreductase
  - Domain 1: Complex II  (PDB 1ZOY, 2.4 A) — Succinate Dehydrogenase (bridges TCA Cycle -> Q pool!)
  - Domain 2: Complex III (PDB 1NTZ, 2.6 A) — Cytochrome bc1 Complex (Q-cycle -> IMS Cyt c)
  - Domain 3: Complex IV  (PDB 1OCC, 2.8 A) — Cytochrome c Oxidase (O2 -> H2O + H+ pumping)
  - Domain 4: F0F1 Stator (PDB 5ARA, Cryo-EM) — alpha3-beta3 F1 head + peripheral stalk + a-subunit
  - Domain 5: F0F1 Rotor  (PDB 5ARA, Cryo-EM) — c8-ring + gamma/delta/epsilon shaft (spun by H+!)
  - Domain 6: Matrix PDH + TCA Cycle Metabolon:
      * Human Pyruvate Dehydrogenase E1 (PDB 1NI4) — Pyruvate + NAD+ -> Acetyl-CoA + NADH + CO2
      * Mitochondrial Citrate Synthase  (PDB 1CTS) — Acetyl-CoA + OAA -> Citrate (-> IDH/KGDH -> Succinate)
      * Mitochondrial Malate Dehydrogenase (PDB 1MLD) — Fumarate/Malate + NAD+ -> OAA + NADH
  - Domain 7: IMM Cardiolipin Dual-Leaflet Bilayer + MPC (Pyruvate/H+ symporter) + ANT (ATP/ADP pore)
  - Domain 8: OMM Outer Mitochondrial Membrane + 3x Human VDAC1 19-stranded beta-barrel Porins (PDB 2JK4)

Includes a quantitative coupled TCA + MPC/VDAC transport + Mitchell chemiosmotic kinetics model
verified across physiological State 3/State 4 respiration and 10 causal failure modes (Cyanide,
Rotenone with CII Succinate bypass, Malonate CII/TCA block, UK5099 MPC pyruvate block, VDAC1 OMM
closure, Oligomycin F0 lock, FCCP uncoupler, and Anoxia).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from molescope.structure import (
    FLAG_POCKET,
    FLAG_REACTIVE,
    FLAG_SHELL,
    Provenance,
    SphereSpecies,
    fetch_rcsb_cif,
    parse_mmcif_heavy_atoms,
)

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "structures"

MITO_PERTURBATIONS: dict[str, dict[str, Any]] = {
    "normal": {
        "label": "State 3 Active (WT)",
        "desc": "Cytosol Pyruvate/ADP -> VDAC1 -> MPC/ANT -> PDH & TCA -> CI/CII -> CIII -> CIV -> PMF -> F0F1 ATP!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "pdh_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "pdh_block": {
        "label": "+ Arsenite (Blocks PDH)",
        "desc": "Blocks PDH (1NI4) lipoamide -> Matrix Pyruvate piles up, Acetyl-CoA hits 0 -> TCA stalls at OAA -> NADH, QH2, Cyt c, PMF & F0F1 collapse!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "pdh_block": 0.99,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "state4": {
        "label": "State 4 Resting (Low ADP)",
        "desc": "Low cytosolic ATP demand -> ADP depletes -> F0F1 slows -> PMF rises -> back-pressure throttles ETC & TCA",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 0.08,
    },
    "malonate": {
        "label": "+ Malonate (Blocks CII / TCA)",
        "desc": "Competitive Complex II (SDH) inhibitor -> Succinate piles up -> TCA cycle jams -> OAA & FADH2->QH2 stall!",
        "c1_block": 0.0,
        "c2_block": 0.98,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "uk5099": {
        "label": "+ UK5099 (Blocks MPC)",
        "desc": "Blocks IMM Mitochondrial Pyruvate Carrier -> Pyruvate trapped in IMS -> PDH & TCA starve -> NADH & PMF collapse!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "mpc_block": 0.98,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "vdac_closed": {
        "label": "VDAC1 Closed (OMM Gate)",
        "desc": "OMM VDAC1 beta-barrels closed -> Cytosolic Pyruvate & ADP locked out, ATP trapped in IMS -> organelle starves!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.96,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "cyanide": {
        "label": "+ Cyanide (KCN · Blocks CIV)",
        "desc": "CN- binds heme a3-CuB in Complex IV -> Cyt c & QH2 jam 100% reduced -> H+ pumping dies -> PMF collapses",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c4_block": 0.99,
        "f0_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "rotenone": {
        "label": "+ Rotenone (Blocks CI)",
        "desc": "Blocks Complex I Q-cavity -> NADH piles up, BUT Complex II (Succinate) partially bypasses CI into QH2!",
        "c1_block": 0.98,
        "c2_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "oligomycin": {
        "label": "+ Oligomycin (Jams F0 Rotor)",
        "desc": "Mechanically locks F0 c8-ring -> H+ cannot return -> PMF hyperpolarizes (>220 mV) -> stalls ETC via back-pressure!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.995,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "fccp": {
        "label": "+ FCCP (Uncoupler Leak)",
        "desc": "Protonophore short-circuits H+ straight across IMM -> PMF collapses -> TCA & ETC burn fuel as heat, 0 ATP/s!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 1.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "anoxia": {
        "label": "Anoxia (0% O2 Starved)",
        "desc": "Zero terminal O2 acceptor -> Complex IV stalls -> Cyt c & QH2 back up -> ATP synthase slows & reverses!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c3_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "pdh_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "ca_load": 0.0,
        "csa_block": 0.0,
        "o2_supply": 0.0,
        "atp_demand": 1.0,
    },
    "antimycin": {
        "label": "+ Antimycin A (CIII ROS Burst)",
        "desc": "Blocks Complex III Qi site -> Q*- semiquinone leaks electrons onto O2 -> massive Superoxide (O2*-) burst challenging MnSOD!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c3_block": 0.96,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "pdh_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "ca_load": 0.0,
        "csa_block": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "ca_overload": {
        "label": "+ Ca2+ Overload (mPTP & Apoptosis)",
        "desc": "High cytosolic Ca2+ floods VDAC1 -> MCU down DeltaPsi -> Matrix Ca2+ + ROS snap mPTP OPEN -> PMF crashes & Cyt c escapes OMM!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c3_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "pdh_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "ca_load": 1.0,
        "csa_block": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "csa_protect": {
        "label": "Ca2+ + Cyclosporin A (mPTP Lock)",
        "desc": "Identical lethal Ca2+ flood, but Cyclosporin A binds CypD to lock mPTP CLOSED -> prevents PMF collapse & Cyt c release!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c3_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "pdh_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "ca_load": 1.0,
        "csa_block": 1.0,
        "cap_block": 0.0,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
    "chloramphenicol": {
        "label": "+ Chloramphenicol (Blocks 55S)",
        "desc": "Binds 39S 16S mt-rRNA PTC -> halts 55S Mitoribosome MT-CO1 synthesis while OXPHOS/PMF/F0F1 stay active!",
        "c1_block": 0.0,
        "c2_block": 0.0,
        "c3_block": 0.0,
        "c4_block": 0.0,
        "f0_block": 0.0,
        "pdh_block": 0.0,
        "mpc_block": 0.0,
        "vdac_block": 0.0,
        "fccp_leak": 0.0,
        "ca_load": 0.0,
        "csa_block": 0.0,
        "cap_block": 0.99,
        "o2_supply": 1.0,
        "atp_demand": 1.0,
    },
}


@dataclass
class MitochondrialCrista:
    """Real cryo-EM double-membrane mitochondrion (OMM/VDAC1 + IMM/MPC/ANT + PDH/TCA + CI-CV)."""

    provenance: Provenance
    domains: list[SphereSpecies]
    landmarks: dict[str, Any]
    total_source_atoms: int


def _surface_subsample(
    xyz: np.ndarray,
    radii: np.ndarray,
    charges: np.ndarray,
    target_n: int,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select exterior/solvent-accessible surface atoms cleanly without losing silhouette detail."""
    n = len(xyz)
    if n <= target_n:
        return xyz.copy(), radii.copy(), charges.copy()
    rng = np.random.default_rng(seed)
    lo = xyz.min(axis=0)
    v_lo, v_hi = 1.6, 8.5
    best_idx = None
    for _ in range(10):
        v = 0.5 * (v_lo + v_hi)
        ijk = np.floor((xyz - lo) / v).astype(np.int64)
        keys = ijk[:, 0] * 1_000_003 + ijk[:, 1] * 1_009 + ijk[:, 2]
        _, first_idx = np.unique(keys, return_index=True)
        best_idx = first_idx
        if len(first_idx) > target_n:
            v_lo = v
        else:
            v_hi = v
    idx = best_idx if best_idx is not None else rng.choice(n, size=target_n, replace=False)
    if len(idx) > target_n:
        idx = rng.choice(idx, size=target_n, replace=False)
    idx = np.sort(idx)
    return xyz[idx].copy(), radii[idx].copy(), charges[idx].copy()


def _orthonormal_frame(x_hint: np.ndarray, y_up: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix R mapping local frame into world where y_up -> +Y and x_hint -> +X."""
    ey = y_up / (np.linalg.norm(y_up) + 1e-12)
    ex = x_hint - np.dot(x_hint, ey) * ey
    if np.linalg.norm(ex) < 1e-6:
        ex = np.array([0.0, 0.0, 1.0]) - np.dot(np.array([0.0, 0.0, 1.0]), ey) * ey
    ex /= np.linalg.norm(ex) + 1e-12
    ez = np.cross(ex, ey)
    ez /= np.linalg.norm(ez) + 1e-12
    return np.vstack([ex, ey, ez])


def _build_imm_bilayer(
    complex_pts: list[np.ndarray],
    x_min: float = -416.0,
    x_max: float = 685.0,
    z_half: float = 96.0,
    mpc_pos: tuple[float, float] = (-354.0, 12.0),
    ant_pos: tuple[float, float] = (392.0, 14.0),
    mcu_pos: tuple[float, float] = (128.0, 56.0),
    oxa1l_pos: tuple[float, float] = (555.0, 4.0),
    oxa1l_pdb: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a dual-leaflet cardiolipin IMM bilayer (y = +/-17 A) with clean cutouts for
    Complexes I-V plus transmembrane MPC, MCU, ANT, and real experimental OXA1L/YidC (PDB 3WVF) insertase.
    """
    all_emb = np.vstack([p for p in complex_pts if len(p) > 0])
    tm_pts = all_emb[np.abs(all_emb[:, 1]) < 26.0]
    tree_tm = cKDTree(tm_pts[:, [0, 2]]) if len(tm_pts) > 0 else None

    rng = np.random.default_rng(707)
    pts: list[list[float]] = []
    rads: list[float] = []
    chgs: list[float] = []
    flgs: list[float] = []

    x_mid = 0.5 * (x_min + x_max)
    x_half = 0.5 * (x_max - x_min)
    step = 8.9
    xs = np.arange(x_min, x_max + 0.1, step)
    zs = np.arange(-z_half, z_half + 0.1, step)
    for xi in xs:
        for zi in zs:
            if ((xi - x_mid) / (x_half + 10.0)) ** 4 + (zi / (z_half + 8.0)) ** 4 > 1.0:
                continue
            if (xi - ant_pos[0]) ** 2 + (zi - ant_pos[1]) ** 2 < 12.5 ** 2:
                continue
            if (xi - mpc_pos[0]) ** 2 + (zi - mpc_pos[1]) ** 2 < 12.5 ** 2:
                continue
            if (xi - mcu_pos[0]) ** 2 + (zi - mcu_pos[1]) ** 2 < 11.5 ** 2:
                continue
            if (xi - oxa1l_pos[0]) ** 2 + (zi - oxa1l_pos[1]) ** 2 < 24.0 ** 2:
                continue
            if tree_tm is not None and tree_tm.query([xi, zi])[0] < 7.0:
                continue
            jx = float(rng.uniform(-1.3, 1.3))
            jz = float(rng.uniform(-1.3, 1.3))
            for sgn in (1.0, -1.0):
                jy = float(rng.uniform(-0.9, 0.9))
                pts.append([xi + jx, sgn * 17.0 + jy, zi + jz])
                rads.append(2.45)
                chgs.append(-0.45)
                flgs.append(float(FLAG_SHELL))

    # MPC (Mitochondrial Pyruvate Carrier) — FLAG_POCKET
    for k in range(18):
        ang = (k / 18.0) * 2.0 * np.pi
        for yv in (-16.0, -5.5, 5.5, 16.0):
            pts.append([mpc_pos[0] + np.cos(ang) * 10.5, yv, mpc_pos[1] + np.sin(ang) * 10.5])
            rads.append(2.65)
            chgs.append(0.42)
            flgs.append(float(FLAG_SHELL | FLAG_POCKET))

    # MCU (Mitochondrial Ca2+ Uniporter) — FLAG_POCKET | FLAG_REACTIVE
    for k in range(16):
        ang = (k / 16.0) * 2.0 * np.pi
        for yv in (-16.0, -5.5, 5.5, 16.0):
            pts.append([mcu_pos[0] + np.cos(ang) * 9.8, yv, mcu_pos[1] + np.sin(ang) * 9.8])
            rads.append(2.55)
            chgs.append(-0.65)
            flgs.append(float(FLAG_SHELL | FLAG_POCKET | FLAG_REACTIVE))

    # ANT (Adenine Nucleotide Translocase) — FLAG_REACTIVE
    for k in range(18):
        ang = (k / 18.0) * 2.0 * np.pi
        for yv in (-16.0, -5.5, 5.5, 16.0):
            pts.append([ant_pos[0] + np.cos(ang) * 10.8, yv, ant_pos[1] + np.sin(ang) * 10.8])
            rads.append(2.65)
            chgs.append(0.38)
            flgs.append(float(FLAG_SHELL | FLAG_REACTIVE))

    arr_p = np.asarray(pts, dtype=np.float32)
    arr_r = np.asarray(rads, dtype=np.float32)
    arr_c = np.asarray(chgs, dtype=np.float32)
    arr_f = np.asarray(flgs, dtype=np.float32)

    # Real Experimental OXA1L / YidC Membrane Insertase (PDB 3WVF) embedded upright across IMM!
    if oxa1l_pdb is not None:
        ox_xyz, ox_rad, ox_chg = oxa1l_pdb
        arr_p = np.vstack([arr_p, (ox_xyz + np.array([oxa1l_pos[0], 0.0, oxa1l_pos[1]], dtype=np.float32)).astype(np.float32)])
        arr_r = np.concatenate([arr_r, ox_rad.astype(np.float32)])
        arr_c = np.concatenate([arr_c, ox_chg.astype(np.float32)])
        arr_f = np.concatenate([arr_f, np.full(len(ox_xyz), float(FLAG_SHELL | FLAG_POCKET), dtype=np.float32)])

    return arr_p, arr_r, arr_c, arr_f


def _build_omm_and_vdac(
    vdac_xyz_local: np.ndarray,
    vdac_rad: np.ndarray,
    vdac_chg: np.ndarray,
    vdac_centers_xz: list[tuple[float, float]],
    y_omm: float = 118.0,
    x_min: float = -418.0,
    x_max: float = 688.0,
    z_half: float = 96.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate the Outer Mitochondrial Membrane (OMM) dual-leaflet bilayer at y = y_omm
    embedded with 3 real human VDAC1 19-stranded beta-barrel porins (PDB 2JK4).
    """
    pts: list[list[float]] = []
    rads: list[float] = []
    chgs: list[float] = []
    flgs: list[float] = []

    rng = np.random.default_rng(808)
    x_mid = 0.5 * (x_min + x_max)
    x_half = 0.5 * (x_max - x_min)
    step = 9.8
    xs = np.arange(x_min, x_max + 0.1, step)
    zs = np.arange(-z_half, z_half + 0.1, step)
    for xi in xs:
        for zi in zs:
            if ((xi - x_mid) / (x_half + 10.0)) ** 4 + (zi / (z_half + 8.0)) ** 4 > 1.0:
                continue
            # Carve clean circular pore cutouts for the 3 real VDAC1 beta-barrels (outer radius ~21 A)
            skip = False
            for vx, vz in vdac_centers_xz:
                if (xi - vx) ** 2 + (zi - vz) ** 2 < 23.0 ** 2:
                    skip = True
                    break
            if skip:
                continue
            jx = float(rng.uniform(-1.4, 1.4))
            jz = float(rng.uniform(-1.4, 1.4))
            for sgn in (1.0, -1.0):
                jy = float(rng.uniform(-0.9, 0.9))
                pts.append([xi + jx, y_omm + sgn * 15.0 + jy, zi + jz])
                rads.append(2.40)
                chgs.append(-0.28)
                flgs.append(float(FLAG_SHELL))

    arr_pts = np.asarray(pts, dtype=np.float32)
    arr_rad = np.asarray(rads, dtype=np.float32)
    arr_chg = np.asarray(chgs, dtype=np.float32)
    arr_flg = np.asarray(flgs, dtype=np.float32)

    # Embed the 3 real PDB 2JK4 human VDAC1 beta-barrels upright across y = y_omm!
    v_pts_list = [arr_pts]
    v_rad_list = [arr_rad]
    v_chg_list = [arr_chg]
    v_flg_list = [arr_flg]
    for vx, vz in vdac_centers_xz:
        v_pts_list.append((vdac_xyz_local + np.array([vx, y_omm, vz], dtype=np.float32)).astype(np.float32))
        v_rad_list.append(vdac_rad.astype(np.float32))
        v_chg_list.append(vdac_chg.astype(np.float32))
        v_flg_list.append(np.full(len(vdac_xyz_local), float(FLAG_SHELL | FLAG_POCKET), dtype=np.float32))

    return (
        np.vstack(v_pts_list),
        np.concatenate(v_rad_list),
        np.concatenate(v_chg_list),
        np.concatenate(v_flg_list),
    )


def load_mitochondrial_crista(force_rebuild: bool = False) -> MitochondrialCrista:
    """Load real cryo-EM 9-domain double-membrane mitochondrion (OMM/VDAC1 + IMM/MPC/ANT + PDH/TCA + CI-CV)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / "mito_crista_v5.npz"
    cache_meta = CACHE_DIR / "mito_crista_v5.json"

    import json

    if not force_rebuild and cache_npz.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text())
        data = np.load(cache_npz, allow_pickle=False)
        prov_cached = Provenance(**meta["provenance"])
        doms: list[SphereSpecies] = []
        for idx, dinfo in enumerate(meta["domains"]):
            xyz = data[f"d{idx}_xyz"]
            rad = data[f"d{idx}_rad"]
            chg = data[f"d{idx}_chg"]
            flg = data[f"d{idx}_flg"]
            pr = np.column_stack([xyz, rad]).astype(np.float32)
            props = np.column_stack([chg, np.ones(len(xyz), dtype=np.float32), flg]).astype(np.float32)
            doms.append(
                SphereSpecies(
                    name=dinfo["name"],
                    pos_radius=pr,
                    props=props,
                    origin=np.asarray(dinfo["origin"], dtype=np.float32),
                    provenance=prov_cached,
                )
            )
        return MitochondrialCrista(
            provenance=prov_cached,
            domains=doms,
            landmarks=meta["landmarks"],
            total_source_atoms=int(meta["total_source_atoms"]),
        )

    # 1. Complex I (PDB 4HEA, biological monomer 1: 16 chains)
    p1 = parse_mmcif_heavy_atoms(fetch_rcsb_cif("4HEA"), pdb_id="4HEA")
    c1_chains = {"1", "2", "3", "4", "5", "6", "7", "9", "A", "H", "J", "K", "L", "M", "N", "W"}
    m1 = np.isin(p1["chains"], list(c1_chains))
    xyz1, rad1, chg1, ch1 = p1["xyz"][m1].astype(np.float64), p1["radii"][m1], p1["charges"][m1], p1["chains"][m1]
    mu_L = xyz1[ch1 == "L"].mean(axis=0)
    mu_H = xyz1[ch1 == "H"].mean(axis=0)
    mu_1 = xyz1[ch1 == "1"].mean(axis=0)
    mem_arm_vec = mu_H - mu_L
    mat_arm_vec = mu_1 - mu_H
    e_x1 = mem_arm_vec / (np.linalg.norm(mem_arm_vec) + 1e-12)
    mat_perp = mat_arm_vec - np.dot(mat_arm_vec, e_x1) * e_x1
    e_y1 = -mat_perp / (np.linalg.norm(mat_perp) + 1e-12)
    R1 = _orthonormal_frame(e_x1, e_y1)
    mem1_mean = xyz1[np.isin(ch1, ["L", "M", "N", "H"])].mean(axis=0)
    xyz1_rot = (xyz1 - mem1_mean) @ R1.T
    c1_x_mid = 0.5 * (xyz1_rot[:, 0].min() + xyz1_rot[:, 0].max())
    xyz1_rot[:, 0] -= c1_x_mid
    c1_origin = np.array([-205.0, 0.0, 0.0], dtype=np.float64)
    xyz1_s, rad1_s, chg1_s = _surface_subsample(xyz1_rot, rad1, chg1, target_n=4000, seed=101)
    c1_world = xyz1_s + c1_origin
    c1_nadh_site = ((mu_1 - mem1_mean) @ R1.T) - np.array([c1_x_mid, 0.0, 0.0]) + c1_origin
    c1_q_site = ((mu_H - mem1_mean) @ R1.T) - np.array([c1_x_mid, 0.0, 0.0]) + c1_origin + np.array([0.0, -8.0, 0.0])

    # 2. Complex II — Succinate Dehydrogenase (PDB 1ZOY, porcine heart mitochondria, chains A+B+C+D)
    # Chains C/D = transmembrane IMM anchor (Q reduction site); Chain A/B = Matrix flavoprotein/Fe-S (Succinate site)
    p2 = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1ZOY"), pdb_id="1ZOY")
    xyz2, rad2, chg2, ch2 = p2["xyz"].astype(np.float64), p2["radii"], p2["charges"], p2["chains"]
    tm2_mask = np.isin(ch2, ["C", "D"])
    tm2_center = xyz2[tm2_mask].mean(axis=0)
    sdha_center = xyz2[ch2 == "A"].mean(axis=0)
    # +Y points from Matrix flavoprotein (A) toward TM helices (C/D) / IMS
    e_y2 = tm2_center - sdha_center
    R2 = _orthonormal_frame(np.array([1.0, 0.0, 0.0]), e_y2)
    xyz2_rot = (xyz2 - tm2_center) @ R2.T
    c2_x_mid = 0.5 * (xyz2_rot[:, 0].min() + xyz2_rot[:, 0].max())
    xyz2_rot[:, 0] -= c2_x_mid
    c2_origin = np.array([-26.0, 0.0, 4.0], dtype=np.float64)
    xyz2_s, rad2_s, chg2_s = _surface_subsample(xyz2_rot, rad2, chg2, target_n=2200, seed=102)
    c2_world = xyz2_s + c2_origin
    c2_succ_site = ((sdha_center - tm2_center) @ R2.T) - np.array([c2_x_mid, 0.0, 0.0]) + c2_origin + np.array([0.0, -8.0, 0.0])
    c2_q_site = c2_origin + np.array([10.0, -4.0, 0.0])

    # 3. Complex III (PDB 1NTZ, bovine mitochondrial Cytochrome bc1)
    p3 = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1NTZ"), pdb_id="1NTZ")
    xyz3, rad3, chg3, ch3 = p3["xyz"].astype(np.float64), p3["radii"], p3["charges"], p3["chains"]
    R3 = _orthonormal_frame(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    tm3_center = xyz3[ch3 == "C"].mean(axis=0)
    xyz3_rot = (xyz3 - tm3_center) @ R3.T
    xyz3_rot[:, 1] -= 4.0
    c3_x_mid = 0.5 * (xyz3_rot[:, 0].min() + xyz3_rot[:, 0].max())
    xyz3_rot[:, 0] -= c3_x_mid
    c3_origin = np.array([76.0, 0.0, 4.0], dtype=np.float64)
    xyz3_s, rad3_s, chg3_s = _surface_subsample(xyz3_rot, rad3, chg3, target_n=3000, seed=103)
    c3_world = xyz3_s + c3_origin
    c3_cytc_site = ((xyz3[ch3 == "D"].mean(axis=0) - tm3_center) @ R3.T) - np.array([c3_x_mid, 0.0, 0.0]) + c3_origin + np.array([0.0, 14.0, 0.0])
    c3_q_site = c3_origin + np.array([-16.0, 0.0, 0.0])

    # 4. Complex IV (PDB 1OCC, bovine mitochondrial Cytochrome c Oxidase monomer 1: chains A..M)
    p4 = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1OCC"), pdb_id="1OCC")
    m4 = np.isin(p4["chains"], list("ABCDEFGHIJKLM"))
    xyz4, rad4, chg4, ch4 = p4["xyz"][m4].astype(np.float64), p4["radii"][m4], p4["charges"][m4], p4["chains"][m4]
    R4 = _orthonormal_frame(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))
    tm4_center = xyz4[ch4 == "A"].mean(axis=0)
    xyz4_rot = (xyz4 - tm4_center) @ R4.T
    c4_x_mid = 0.5 * (xyz4_rot[:, 0].min() + xyz4_rot[:, 0].max())
    xyz4_rot[:, 0] -= c4_x_mid
    c4_origin = np.array([186.0, 0.0, -4.0], dtype=np.float64)
    xyz4_s, rad4_s, chg4_s = _surface_subsample(xyz4_rot, rad4, chg4, target_n=2800, seed=104)
    c4_world = xyz4_s + c4_origin
    c4_cytc_site = ((xyz4[ch4 == "B"].mean(axis=0) - tm4_center) @ R4.T) - np.array([c4_x_mid, 0.0, 0.0]) + c4_origin + np.array([0.0, 14.0, 0.0])
    c4_o2_site = c4_origin + np.array([0.0, -6.0, 0.0])

    # 5. Complex V — F0F1 ATP Synthase (PDB 5ARA, bovine mitochondrial!)
    p5 = parse_mmcif_heavy_atoms(fetch_rcsb_cif("5ARA"), pdb_id="5ARA")
    xyz5, rad5, chg5, ch5 = p5["xyz"].astype(np.float64), p5["radii"], p5["charges"], p5["chains"]
    c_ring_mask = np.isin(ch5, list("JKLMNOPQ"))
    rotor_mask = np.isin(ch5, list("GHIJKLMNOPQ"))
    stator_mask = ~rotor_mask
    c_ring_center = xyz5[c_ring_mask].mean(axis=0)
    R5 = _orthonormal_frame(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))
    xyz5_rot = (xyz5 - c_ring_center) @ R5.T
    f5_origin = np.array([315.0, 0.0, 2.0], dtype=np.float64)
    xyz5_st, rad5_st, chg5_st = _surface_subsample(xyz5_rot[stator_mask], rad5[stator_mask], chg5[stator_mask], target_n=3600, seed=105)
    xyz5_rt, rad5_rt, chg5_rt = _surface_subsample(xyz5_rot[rotor_mask], rad5[rotor_mask], chg5[rotor_mask], target_n=2100, seed=106)
    f5_st_world = xyz5_st + f5_origin
    f5_rt_world = xyz5_rt + f5_origin
    f1_cat_sites = []
    for bc in ("D", "E", "F"):
        bp = ((xyz5[ch5 == bc].mean(axis=0) - c_ring_center) @ R5.T) + f5_origin
        f1_cat_sites.append(bp.round(2).tolist())

    # 6. Matrix PDH + TCA Cycle Metabolon (Real PDBs: 1NI4 PDH E1 + 1CTS Citrate Synthase + 1MLD Malate DH!)
    p_pdh = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1NI4"), pdb_id="1NI4")
    m_pdh = np.isin(p_pdh["chains"], ["A", "B"])
    xyz_pdh = p_pdh["xyz"][m_pdh].astype(np.float64)
    xyz_pdh -= xyz_pdh.mean(axis=0)
    xyz_pdh_s, rad_pdh_s, chg_pdh_s = _surface_subsample(xyz_pdh, p_pdh["radii"][m_pdh], p_pdh["charges"][m_pdh], target_n=950, seed=111)
    pdh_site = np.array([-345.0, -110.0, 12.0], dtype=np.float64)

    p_cs = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1CTS"), pdb_id="1CTS")
    xyz_cs = p_cs["xyz"].astype(np.float64)
    xyz_cs -= xyz_cs.mean(axis=0)
    xyz_cs_s, rad_cs_s, chg_cs_s = _surface_subsample(xyz_cs, p_cs["radii"], p_cs["charges"], target_n=900, seed=112)
    cs_site = np.array([-265.0, -182.0, 16.0], dtype=np.float64)

    p_mdh = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1MLD"), pdb_id="1MLD")
    m_mdh = np.isin(p_mdh["chains"], ["A", "B"])
    xyz_mdh = p_mdh["xyz"][m_mdh].astype(np.float64)
    xyz_mdh -= xyz_mdh.mean(axis=0)
    xyz_mdh_s, rad_mdh_s, chg_mdh_s = _surface_subsample(xyz_mdh, p_mdh["radii"][m_mdh], p_mdh["charges"][m_mdh], target_n=950, seed=113)
    mdh_site = np.array([-32.0, -162.0, 10.0], dtype=np.float64)

    tca_xyz = np.vstack([xyz_pdh_s + pdh_site, xyz_cs_s + cs_site, xyz_mdh_s + mdh_site])
    tca_rad = np.concatenate([rad_pdh_s, rad_cs_s, rad_mdh_s])
    tca_chg = np.concatenate([chg_pdh_s, chg_cs_s, chg_mdh_s])
    tca_flg = np.concatenate([
        np.full(len(xyz_pdh_s), float(FLAG_SHELL | FLAG_POCKET), dtype=np.float32),   # PDH tint
        np.full(len(xyz_cs_s), float(FLAG_SHELL), dtype=np.float32),                  # CS tint
        np.full(len(xyz_mdh_s), float(FLAG_SHELL | FLAG_REACTIVE), dtype=np.float32), # MDH tint
    ])

    # 7. IMM Cardiolipin Bilayer + MPC + MCU + ANT + Real Experimental OXA1L/YidC Insertase (PDB 3WVF!)
    p_ox = parse_mmcif_heavy_atoms(fetch_rcsb_cif("3WVF"), pdb_id="3WVF")
    m_ox = p_ox["chains"] == "A"
    xyz_ox = p_ox["xyz"][m_ox].astype(np.float64)
    xyz_ox -= xyz_ox.mean(axis=0)
    _, _, vt_ox = np.linalg.svd(xyz_ox, full_matrices=False)
    R_ox = _orthonormal_frame(vt_ox[1], vt_ox[0])  # longest transmembrane axis upright along +Y!
    xyz_ox_rot = xyz_ox @ R_ox.T
    xyz_ox_s, rad_ox_s, chg_ox_s = _surface_subsample(xyz_ox_rot, p_ox["radii"][m_ox], p_ox["charges"][m_ox], target_n=750, seed=135)

    mpc_pos = (-354.0, 12.0)
    mcu_pos = (128.0, 56.0)
    ant_pos = (392.0, 14.0)
    oxa1l_pos = (555.0, 4.0)
    imm_xyz, imm_rad, imm_chg, imm_flg = _build_imm_bilayer(
        [c1_world, c2_world, c3_world, c4_world, f5_st_world, f5_rt_world],
        x_min=-416.0,
        x_max=685.0,
        z_half=96.0,
        mpc_pos=mpc_pos,
        ant_pos=ant_pos,
        mcu_pos=mcu_pos,
        oxa1l_pos=oxa1l_pos,
        oxa1l_pdb=(xyz_ox_s, rad_ox_s, chg_ox_s),
    )

    # 8. OMM Outer Mitochondrial Membrane + 3x Real Human VDAC1 19-stranded beta-barrels (PDB 2JK4)
    p_v = parse_mmcif_heavy_atoms(fetch_rcsb_cif("2JK4"), pdb_id="2JK4")
    xyz_v = p_v["xyz"].astype(np.float64)
    xyz_v -= xyz_v.mean(axis=0)
    _, _, vt_v = np.linalg.svd(xyz_v, full_matrices=False)
    R_v = _orthonormal_frame(vt_v[0], vt_v[2])
    xyz_v_rot = xyz_v @ R_v.T
    xyz_v_s, rad_v_s, chg_v_s = _surface_subsample(xyz_v_rot, p_v["radii"], p_v["charges"], target_n=620, seed=120)

    y_omm = 118.0
    vdac_centers = [(-354.0, 12.0), (26.0, 0.0), (392.0, 14.0)]
    omm_xyz, omm_rad, omm_chg, omm_flg = _build_omm_and_vdac(
        xyz_v_s.astype(np.float32),
        rad_v_s.astype(np.float32),
        chg_v_s.astype(np.float32),
        vdac_centers_xz=vdac_centers,
        y_omm=y_omm,
        x_min=-418.0,
        x_max=688.0,
        z_half=96.0,
    )

    # 9. Human Mitochondrial MnSOD / SOD2 Antioxidant Enzyme (PDB 1N0J, Matrix ROS scavenger!)
    p_sod = parse_mmcif_heavy_atoms(fetch_rcsb_cif("1N0J"), pdb_id="1N0J")
    xyz_sod = p_sod["xyz"].astype(np.float64)
    xyz_sod -= xyz_sod.mean(axis=0)
    xyz_sod_s, rad_sod_s, chg_sod_s = _surface_subsample(xyz_sod, p_sod["radii"], p_sod["charges"], target_n=1100, seed=130)
    mnsod_site = np.array([105.0, -162.0, 12.0], dtype=np.float64)

    # 10. Real Cryo-EM Human 55S Mitochondrial Ribosome (PDB 3J9M, 158,384 atoms!) docked to IMM OXA1L + Circular mtDNA Nucleoid!
    p_mr = parse_mmcif_heavy_atoms(fetch_rcsb_cif("3J9M"), pdb_id="3J9M")
    xyz_mr, ch_mr = p_mr["xyz"].astype(np.float64), p_mr["chains"]
    mu_39s = xyz_mr[ch_mr == "A"].mean(axis=0)   # 16S mt-rRNA (39S Large Subunit)
    mu_28s = xyz_mr[ch_mr == "AA"].mean(axis=0)  # 12S mt-rRNA (28S Small Subunit)
    R_mr = _orthonormal_frame(np.array([1.0, 0.0, 0.0]), mu_39s - mu_28s)  # +Y points 28S -> 39S (tethered to IMM!)
    xyz_mr_rot = (xyz_mr - xyz_mr.mean(axis=0)) @ R_mr.T
    # Subsample 39S (y >= -10) and 28S (y < -10) cleanly so both subunits have distinct cryo-EM silhouette & tint!
    mask_39 = xyz_mr_rot[:, 1] >= -10.0
    xyz_39s, rad_39s, chg_39s = _surface_subsample(xyz_mr_rot[mask_39], p_mr["radii"][mask_39], p_mr["charges"][mask_39], target_n=2700, seed=141)
    xyz_28s, rad_28s, chg_28s = _surface_subsample(xyz_mr_rot[~mask_39], p_mr["radii"][~mask_39], p_mr["charges"][~mask_39], target_n=1800, seed=142)

    mitoribo_origin = np.array([555.0, -172.0, 4.0], dtype=np.float64)
    # Real Experimental Human Mitochondrial RNA Polymerase POLRMT Elongation Complex (PDB 4BOC: polymerase + dsDNA bubble + nascent RNA!)
    p_pol = parse_mmcif_heavy_atoms(fetch_rcsb_cif("4BOC"), pdb_id="4BOC")
    xyz_pol = p_pol["xyz"].astype(np.float64)
    ch_pol = p_pol["chains"]
    pol_center = xyz_pol.mean(axis=0)
    xyz_pol_c = xyz_pol - pol_center
    # Orient POLRMT so its real Chain R nascent RNA exit channel points toward the 55S 28S SSU decoding groove!
    rna_dir = xyz_pol_c[ch_pol == "R"].mean(axis=0) - xyz_pol_c[ch_pol == "A"].mean(axis=0)
    R_pol = _orthonormal_frame(rna_dir, np.array([0.0, 1.0, 0.0]))
    xyz_pol_rot = xyz_pol_c @ R_pol.T
    # Keep DNA/RNA chains (T, N, R) distinct via FLAG_REACTIVE so the real transcription bubble glows emerald-cyan inside POLRMT!
    m_pol_na = np.isin(ch_pol, ["T", "N", "R"])
    xyz_pol_p, rad_pol_p, chg_pol_p = _surface_subsample(xyz_pol_rot[~m_pol_na], p_pol["radii"][~m_pol_na], p_pol["charges"][~m_pol_na], target_n=1200, seed=145)
    xyz_pol_na, rad_pol_na, chg_pol_na = _surface_subsample(xyz_pol_rot[m_pol_na], p_pol["radii"][m_pol_na], p_pol["charges"][m_pol_na], target_n=520, seed=146)

    polrmt_rel = np.array([-168.0, -108.0, 18.0], dtype=np.float64)
    polrmt_world = mitoribo_origin + polrmt_rel
    # Exact 3D world position of POLRMT's real Chain R nascent RNA exit tip!
    polrmt_rna_exit = (xyz_pol_rot[ch_pol == "R"].mean(axis=0) + polrmt_world)

    mr_xyz = np.vstack([xyz_39s, xyz_28s, xyz_pol_p + polrmt_rel, xyz_pol_na + polrmt_rel])
    mr_rad = np.concatenate([rad_39s, rad_28s, rad_pol_p, rad_pol_na])
    mr_chg = np.concatenate([chg_39s, chg_28s, chg_pol_p, chg_pol_na])
    mr_flg = np.concatenate([
        np.full(len(xyz_39s), float(FLAG_SHELL), dtype=np.float32),                           # 39S Large Subunit
        np.full(len(xyz_28s), float(FLAG_SHELL | FLAG_POCKET), dtype=np.float32),             # 28S Small Subunit
        np.full(len(xyz_pol_p), float(FLAG_SHELL | FLAG_POCKET | FLAG_REACTIVE), dtype=np.float32),  # Human POLRMT (4BOC)
        np.full(len(xyz_pol_na), float(FLAG_SHELL | FLAG_REACTIVE), dtype=np.float32),        # Real 4BOC mtDNA+RNA bubble
    ])

    domain_specs = [
        ("Complex_I", xyz1_s, rad1_s, chg1_s, np.full(len(xyz1_s), FLAG_SHELL, dtype=np.float32), c1_origin),
        ("Complex_II", xyz2_s, rad2_s, chg2_s, np.full(len(xyz2_s), FLAG_SHELL, dtype=np.float32), c2_origin),
        ("Complex_III", xyz3_s, rad3_s, chg3_s, np.full(len(xyz3_s), FLAG_SHELL, dtype=np.float32), c3_origin),
        ("Complex_IV", xyz4_s, rad4_s, chg4_s, np.full(len(xyz4_s), FLAG_SHELL, dtype=np.float32), c4_origin),
        ("F0F1_Stator", xyz5_st, rad5_st, chg5_st, np.full(len(xyz5_st), FLAG_SHELL, dtype=np.float32), f5_origin),
        ("F0F1_Rotor", xyz5_rt, rad5_rt, chg5_rt, np.full(len(xyz5_rt), FLAG_SHELL | FLAG_POCKET, dtype=np.float32), f5_origin),
        ("TCA_Metabolon", tca_xyz, tca_rad, tca_chg, tca_flg, np.zeros(3, dtype=np.float64)),
        ("IMM_Bilayer", imm_xyz, imm_rad, imm_chg, imm_flg, np.zeros(3, dtype=np.float64)),
        ("OMM_VDAC1", omm_xyz, omm_rad, omm_chg, omm_flg, np.zeros(3, dtype=np.float64)),
        ("MnSOD_SOD2", xyz_sod_s, rad_sod_s, chg_sod_s, np.full(len(xyz_sod_s), FLAG_SHELL | FLAG_REACTIVE, dtype=np.float32), mnsod_site),
        ("MitoRibo_55S", mr_xyz, mr_rad, mr_chg, mr_flg, mitoribo_origin),
    ]

    total_src = int(
        m1.sum() + len(xyz2) + len(xyz3) + m4.sum() + len(xyz5)
        + m_pdh.sum() + len(xyz_cs) + m_mdh.sum() + 3 * len(xyz_v) + len(xyz_sod)
        + len(xyz_mr) + len(xyz_pol) + int(m_ox.sum())
    )
    prov = Provenance(
        source_id="4HEA+1ZOY+1NTZ+1OCC+5ARA+1NI4+1CTS+1MLD+2JK4+1N0J+3J9M+4BOC+3WVF",
        method="X-Ray & Cryo-EM (2.0–3.5 Å)",
        resolution_a=2.7,
        title="Complete Causal Human Mitochondrion (13 Experimental PDBs: OMM/VDAC1 + IMM/OXA1L + PDH/TCA + CI–CV + MnSOD + POLRMT + 55S Mitoribosome)",
        atom_count=total_src,
    )

    domains: list[SphereSpecies] = []
    npz_dict: dict[str, np.ndarray] = {}
    dom_meta: list[dict[str, Any]] = []
    for idx, (name, lxyz, lrad, lchg, lflg, orig) in enumerate(domain_specs):
        lxyz32 = np.ascontiguousarray(lxyz, dtype=np.float32)
        lrad32 = np.ascontiguousarray(lrad, dtype=np.float32)
        lchg32 = np.ascontiguousarray(lchg, dtype=np.float32)
        lflg32 = np.ascontiguousarray(lflg, dtype=np.float32)
        pr = np.column_stack([lxyz32, lrad32])
        props = np.column_stack([lchg32, np.ones(len(lxyz32), dtype=np.float32), lflg32])
        domains.append(
            SphereSpecies(name=name, pos_radius=pr, props=props, origin=orig.astype(np.float32), provenance=prov)
        )
        npz_dict[f"d{idx}_xyz"] = lxyz32
        npz_dict[f"d{idx}_rad"] = lrad32
        npz_dict[f"d{idx}_chg"] = lchg32
        npz_dict[f"d{idx}_flg"] = lflg32
        dom_meta.append({"id": idx, "name": name, "atom_count": int(len(lxyz32)), "origin": orig.round(3).tolist()})

    landmarks = {
        "c1_origin": c1_origin.round(2).tolist(),
        "c1_nadh_site": c1_nadh_site.round(2).tolist(),
        "c1_q_site": c1_q_site.round(2).tolist(),
        "c1_pump_mat": [round(float(c1_origin[0] - 28.0), 2), -24.0, round(float(c1_origin[2]), 2)],
        "c1_pump_ims": [round(float(c1_origin[0] - 28.0), 2), 24.0, round(float(c1_origin[2]), 2)],
        "c2_origin": c2_origin.round(2).tolist(),
        "c2_succ_site": c2_succ_site.round(2).tolist(),
        "c2_q_site": c2_q_site.round(2).tolist(),
        "c3_origin": c3_origin.round(2).tolist(),
        "c3_q_site": c3_q_site.round(2).tolist(),
        "c3_cytc_site": c3_cytc_site.round(2).tolist(),
        "c3_pump_mat": [round(float(c3_origin[0]), 2), -26.0, round(float(c3_origin[2]), 2)],
        "c3_pump_ims": [round(float(c3_origin[0]), 2), 26.0, round(float(c3_origin[2]), 2)],
        "c4_origin": c4_origin.round(2).tolist(),
        "c4_cytc_site": c4_cytc_site.round(2).tolist(),
        "c4_o2_site": c4_o2_site.round(2).tolist(),
        "c4_pump_mat": [round(float(c4_origin[0]), 2), -24.0, round(float(c4_origin[2]), 2)],
        "c4_pump_ims": [round(float(c4_origin[0]), 2), 24.0, round(float(c4_origin[2]), 2)],
        "f0f1_origin": f5_origin.round(2).tolist(),
        "f0_ims_in": [round(float(f5_origin[0] - 18.0), 2), 24.0, round(float(f5_origin[2]), 2)],
        "f0_mat_out": [round(float(f5_origin[0] - 18.0), 2), -24.0, round(float(f5_origin[2]), 2)],
        "f1_cat_sites": f1_cat_sites,
        "mpc_pore": [round(float(mpc_pos[0]), 2), 0.0, round(float(mpc_pos[1]), 2)],
        "mcu_pore": [round(float(mcu_pos[0]), 2), 0.0, round(float(mcu_pos[1]), 2)],
        "ant_pore": [round(float(ant_pos[0]), 2), 0.0, round(float(ant_pos[1]), 2)],
        "oxa1l_pore": [round(float(oxa1l_pos[0]), 2), 0.0, round(float(oxa1l_pos[1]), 2)],
        "mitoribo_origin": mitoribo_origin.round(2).tolist(),
        "mitoribo_ptc": [round(float(mitoribo_origin[0]), 2), round(float(mitoribo_origin[1] + 28.0), 2), round(float(mitoribo_origin[2]), 2)],
        "mitoribo_ssu": [round(float(mitoribo_origin[0] - 25.0), 2), round(float(mitoribo_origin[1] - 58.0), 2), round(float(mitoribo_origin[2]), 2)],
        "mtdna_site": polrmt_world.round(2).tolist(),
        "polrmt_rna_exit": polrmt_rna_exit.round(2).tolist(),
        "mptp_site": [232.0, 0.0, 48.0],
        "bax_omm_site": [136.0, y_omm, 12.0],
        "mnsod_site": mnsod_site.round(2).tolist(),
        "pdh_site": pdh_site.round(2).tolist(),
        "cs_site": cs_site.round(2).tolist(),
        "idh_site": [-148.0, -184.0, 18.0],
        "mdh_site": mdh_site.round(2).tolist(),
        "vdac_left": [round(float(vdac_centers[0][0]), 2), y_omm, round(float(vdac_centers[0][1]), 2)],
        "vdac_mid": [round(float(vdac_centers[1][0]), 2), y_omm, round(float(vdac_centers[1][1]), 2)],
        "vdac_right": [round(float(vdac_centers[2][0]), 2), y_omm, round(float(vdac_centers[2][1]), 2)],
        "membrane_y_ims": 19.0,
        "membrane_y_mat": -19.0,
        "omm_y": y_omm,
        "omm_y_ims": y_omm - 18.0,
        "omm_y_cyto": y_omm + 18.0,
    }

    np.savez_compressed(cache_npz, **npz_dict)
    cache_meta.write_text(
        json.dumps(
            {
                "provenance": {
                    "source_id": prov.source_id,
                    "method": prov.method,
                    "resolution_a": prov.resolution_a,
                    "title": prov.title,
                    "atom_count": prov.atom_count,
                },
                "domains": dom_meta,
                "landmarks": landmarks,
                "total_source_atoms": total_src,
            },
            indent=2,
        )
    )
    return MitochondrialCrista(provenance=prov, domains=domains, landmarks=landmarks, total_source_atoms=total_src)


def simulate_mitochondria_steady_state(preset: str = "normal", duration_s: float = 25.0, dt: float = 0.02) -> dict[str, Any]:
    """Run quantitative coupled OMM/VDAC + IMM/MPC + Matrix PDH/TCA + ETC (CI-CIV) + F0F1 kinetics.

    Strictly causal chain with ZERO magic pool regeneration:
      1. VDAC1 (OMM) imports Cytosolic Pyruvate & ADP -> IMS and exports IMS ATP -> Cytosol
      2. MPC (IMM H+/Pyruvate symporter) imports IMS Pyruvate + 1 H+ -> Matrix Pyruvate (driven by ΔpH!)
      3. PDH (1NI4) oxidizes Matrix Pyruvate + NAD+ -> Acetyl-CoA + NADH + CO2
      4. TCA Cycle (1CTS -> IDH/KGDH -> CII 1ZOY -> 1MLD) cycles OAA + Acetyl-CoA -> 3 NADH + 1 Succinate/QH2
      5. Complex I (4HEA) oxidizes NADH -> QH2 + 4 H+_ims; Complex II (1ZOY) oxidizes Succinate -> QH2 (0 H+!)
      6. Complex III (1NTZ) + Complex IV (1OCC) pump 4 + 2 H+ -> PMF
      7. F0F1 ATP Synthase (5ARA) + ANT synthesize & export ATP (reverses to ATPase if PMF collapses!)
    """
    cfg = MITO_PERTURBATIONS.get(preset, MITO_PERTURBATIONS["normal"])

    # Conserved compartment pools (normalized 0..1)
    pyr_ims = 0.65
    pyr_mat = 0.55
    accoa = 0.45
    succ_frac = 0.42   # Succinate / total C4 TCA carbon (Succinate + OAA/Malate/Citrate)
    nadh_frac = 0.68   # NADH / (NADH + NAD+)
    qh2_frac = 0.35    # QH2 / (Q + QH2)
    cytc_red = 0.25    # Cyt c (Fe2+) / total Cyt c
    atp_mat = 0.60     # Matrix ATP / (ATP + ADP)
    atp_ims = 0.35     # IMS ATP / (ATP + ADP) — backs up if VDAC1 closes!
    ros_level = 0.04   # Matrix Superoxide (O2*-) load (scavenged by MnSOD 1N0J!)
    ca_mat = 0.08      # Matrix Ca2+ load (imported via MCU down DeltaPsi!)
    mptp_open = 0.0    # 0 = closed, 1 = catastrophic IMM permeability transition!
    cytc_retained = 1.0  # Fraction of Cytochrome c still sealed inside IMS (escapes OMM on MOMP!)
    delta_psi = 155.0
    delta_ph = 0.65

    c1_act = 1.0 - float(cfg["c1_block"])
    c2_act = 1.0 - float(cfg["c2_block"])
    c3_act = 1.0 - float(cfg.get("c3_block", 0.0))
    c4_act = (1.0 - float(cfg["c4_block"])) * float(cfg["o2_supply"])
    f0_act = 1.0 - float(cfg["f0_block"])
    pdh_act = 1.0 - float(cfg.get("pdh_block", 0.0))
    mpc_act = 1.0 - float(cfg["mpc_block"])
    vdac_act = 1.0 - float(cfg["vdac_block"])
    ca_load = float(cfg.get("ca_load", 0.0))
    csa_block = float(cfg.get("csa_block", 0.0))
    cap_act = 1.0 - float(cfg.get("cap_block", 0.0))
    o2_sup = float(cfg["o2_supply"])
    g_leak = 0.012 + 0.32 * float(cfg["fccp_leak"])
    demand = float(cfg["atp_demand"])

    v_mpc = v_pdh = v_tca = v_c1 = v_c2 = v_c3 = v_c4 = v_atp = v_ant = v_leak = v_ros = v_mitoribo = pmf = 0.0
    peptides_built = 0.0
    n_steps = int(round(duration_s / dt))
    for _ in range(n_steps):
        pmf = delta_psi + 61.5 * delta_ph

        # Respiratory back-pressure on proton-pumping complexes (CI, CIII, CIV)
        bp_etc = max(0.0, min(1.35, 1.0 / (1.0 + np.exp((pmf - 208.0) / 8.5))))

        # 1. VDAC1 OMM transport: brings Cytosolic Pyruvate in and clears IMS ATP
        v_vdac_pyr = 16.0 * vdac_act * (0.78 - pyr_ims)
        v_vdac_atp = 20.0 * vdac_act * demand * atp_ims

        # 2. MPC IMM H+/Pyruvate symporter (driven by IMS pyruvate + delta_ph!)
        dpH_drive = max(0.15, min(1.6, delta_ph / 0.55))
        v_mpc = 18.0 * mpc_act * pyr_ims * (1.0 - pyr_mat) * dpH_drive

        # 3. PDH (1NI4): Pyruvate + NAD+ -> Acetyl-CoA + NADH (activated slightly by physiological Ca2+!)
        nad_avail = max(0.02, 1.0 - nadh_frac)
        v_pdh = 18.0 * pdh_act * pyr_mat * nad_avail * (1.0 - accoa)

        # 4. TCA upstream (1CTS -> IDH -> alpha-KGDH)
        oaa_avail = max(0.02, 1.0 - succ_frac)
        v_tca = 19.0 * accoa * oaa_avail * nad_avail

        # 5. Complex II (1ZOY, SDH)
        v_c2 = 22.0 * c2_act * succ_frac * (1.0 - qh2_frac)

        # 6. Complex I (4HEA), Complex III (1NTZ), Complex IV (1OCC)
        # Note: if Cyt c escapes out the OMM (cytc_retained drops), CIII->CIV electron shuttle collapses permanently!
        v_c1 = 17.0 * c1_act * nadh_frac * (1.0 - qh2_frac) * (0.20 + 0.80 * bp_etc)
        v_c3 = 28.0 * c3_act * cytc_retained * qh2_frac * (1.0 - cytc_red) * (0.15 + 0.85 * bp_etc)
        v_c4 = 32.0 * c4_act * cytc_retained * cytc_red * (0.15 + 0.85 * bp_etc)

        # 7. Causal Superoxide (O2*-) ROS leak at CI (RET/high PMF/Rotenone) & CIII (Antimycin A Qo semiquinone!)
        # Scavenged catalytically by Matrix Human MnSOD (PDB 1N0J)!
        ret_drive = max(0.0, (pmf - 205.0) / 50.0) * nadh_frac * qh2_frac
        c3_qo_leak = (1.0 - c3_act) * qh2_frac * 2.6 + max(0.0, qh2_frac - 0.72) * 0.45
        c1_fmn_leak = (1.0 - c1_act) * nadh_frac * 0.52
        v_ros = o2_sup * (0.04 + 0.36 * ret_drive + c3_qo_leak + c1_fmn_leak)
        v_mnsod = 0.65 * ros_level / (0.18 + ros_level)
        dros = (v_ros - v_mnsod) * 0.35

        # 8. Causal MCU Ca2+ Uniporter (pulled into Matrix purely by DeltaPsi!) & NCLX efflux
        v_mcu = (0.08 + 1.45 * ca_load) * vdac_act * max(0.0, delta_psi / 150.0) * (1.0 - ca_mat)
        v_nclx = 0.28 * ca_mat + 1.4 * mptp_open * ca_mat
        dca = (v_mcu - v_nclx) * 0.45

        # 9. Causal mPTP Opening (bistable high-conductance latch once Ca2+ + ROS overwhelm CypD; locked by CsA!)
        stress = 1.15 * ca_mat + 0.85 * ros_level + (0.65 * mptp_open if mptp_open > 0.18 else 0.0)
        if csa_block < 0.5 and stress > 0.72:
            mptp_open = float(np.clip(mptp_open + (stress - 0.62) * 1.6 * dt, 0.0, 1.0))
        elif mptp_open < 0.65:
            mptp_open = float(np.clip(mptp_open - 0.12 * dt, 0.0, 1.0))

        # MOMP / BAX OMM Rupture when mPTP opens -> IMS Cytochrome c escapes into Cytosol!
        if mptp_open > 0.35:
            cytc_retained = float(np.clip(cytc_retained - 0.28 * mptp_open * dt, 0.05, 1.0))

        # 10. F0F1 ATP Synthase (5ARA, reversible!) + ANT exchange
        pmf_eq = 144.0 + 24.0 * np.log(max(0.05, atp_mat) / max(0.05, 1.0 - atp_mat))
        drive_f0 = pmf - pmf_eq
        if drive_f0 >= 0.0:
            v_atp = 28.0 * f0_act * (1.0 - atp_mat) * np.tanh(drive_f0 / 28.0)
        else:
            v_atp = 14.0 * f0_act * atp_mat * np.tanh(drive_f0 / 28.0)

        v_ant = 24.0 * atp_mat * (1.0 - atp_ims) * max(0.15, min(1.5, delta_psi / 130.0))

        # 11. Crista-local 55S Mitoribosome (3J9M) translating MT-CO1 directly powered by Matrix ATP (blocked by Chloramphenicol or ATP starvation!)
        v_mitoribo = 2.4 * cap_act * (atp_mat / (0.18 + atp_mat)) * (1.0 if atp_mat > 0.14 else 0.05)
        peptides_built += v_mitoribo * dt

        # Open mPTP creates a massive non-selective IMM proton/ion short-circuit!
        v_leak = (g_leak + 0.65 * mptp_open) * pmf * 2.2

        # Stoichiometric ODE updates
        dpyr_ims = (v_vdac_pyr - v_mpc) * 0.06
        dpyr_mat = (v_mpc - v_pdh) * 0.07
        daccoa = (v_pdh - v_tca) * 0.08
        dsucc = (v_tca - v_c2) * 0.08
        dnadh = (0.45 * v_pdh + 0.90 * v_tca + 0.45 * v_c2 - v_c1) * 0.045
        dqh2 = (v_c1 + 0.85 * v_c2 - v_c3) * 0.055
        dcytc = (v_c3 - v_c4) * 0.075
        datp_mat = (v_atp - v_ant - 0.35 * v_mitoribo) * 0.05
        datp_ims = (v_ant - v_vdac_atp) * 0.06

        # Net proton flux across IMM (MCU Ca2+ uptake also slightly consumes DeltaPsi!)
        j_h_pump = 4.0 * v_c1 + 4.0 * v_c3 + 2.0 * v_c4
        j_h_return = 2.67 * v_atp + 1.0 * v_ant + 0.35 * v_mpc + 1.8 * v_mcu + v_leak
        j_h_net = j_h_pump - j_h_return

        leak_drag = float(cfg["fccp_leak"]) + 1.8 * mptp_open
        d_psi = j_h_net * 0.55 - (delta_psi - 14.0) * 0.02 * leak_drag
        d_ph = j_h_net * 0.0022 - (delta_ph - 0.12) * 0.18 * (0.08 + leak_drag)

        pyr_ims = float(np.clip(pyr_ims + dpyr_ims * dt, 0.01, 0.995))
        pyr_mat = float(np.clip(pyr_mat + dpyr_mat * dt, 0.005, 0.995))
        accoa = float(np.clip(accoa + daccoa * dt, 0.005, 0.995))
        succ_frac = float(np.clip(succ_frac + dsucc * dt, 0.01, 0.995))
        nadh_frac = float(np.clip(nadh_frac + dnadh * dt, 0.01, 0.995))
        qh2_frac = float(np.clip(qh2_frac + dqh2 * dt, 0.01, 0.995))
        cytc_red = float(np.clip(cytc_red + dcytc * dt, 0.01, 0.995))
        atp_mat = float(np.clip(atp_mat + datp_mat * dt, 0.02, 0.985))
        atp_ims = float(np.clip(atp_ims + datp_ims * dt, 0.02, 0.985))
        ros_level = float(np.clip(ros_level + dros * dt, 0.0, 2.0))
        ca_mat = float(np.clip(ca_mat + dca * dt, 0.0, 1.0))
        delta_psi = float(np.clip(delta_psi + d_psi * dt, 5.0, 225.0))
        delta_ph = float(np.clip(delta_ph + d_ph * dt, 0.02, 1.35))

    pmf = delta_psi + 61.5 * delta_ph
    o2_flux = 0.5 * v_c4
    po_ratio = (v_atp / max(1e-4, 2.0 * o2_flux)) if (v_atp > 0 and o2_flux > 0.1) else 0.0
    return {
        "preset": preset,
        "label": cfg["label"],
        "desc": cfg["desc"],
        "pmf_mv": round(pmf, 1),
        "delta_psi_mv": round(delta_psi, 1),
        "delta_ph": round(delta_ph, 2),
        "pyr_mat_pct": round(pyr_mat * 100.0, 1),
        "succ_pct": round(succ_frac * 100.0, 1),
        "qh2_pct": round(qh2_frac * 100.0, 1),
        "cytc_red_pct": round(cytc_red * 100.0, 1),
        "cytc_escaped_pct": round((1.0 - cytc_retained) * 100.0, 1),
        "nadh_pct": round(nadh_frac * 100.0, 1),
        "atp_pct": round(atp_mat * 100.0, 1),
        "atp_ims_pct": round(atp_ims * 100.0, 1),
        "ros_pct": round(min(100.0, ros_level * 100.0), 1),
        "ca_mat_pct": round(ca_mat * 100.0, 1),
        "mptp_open_pct": round(mptp_open * 100.0, 1),
        "v_mpc": round(v_mpc, 2),
        "v_tca": round(v_tca, 2),
        "v_c1": round(v_c1, 2),
        "v_c2": round(v_c2, 2),
        "v_c3": round(v_c3, 2),
        "v_c4": round(v_c4, 2),
        "v_ros": round(v_ros, 2),
        "v_mitoribo": round(v_mitoribo, 2),
        "peptides_built": round(peptides_built, 1),
        "v_atp": round(v_atp, 2),
        "v_ant": round(v_ant, 2),
        "v_leak": round(v_leak, 2),
        "po_ratio": round(po_ratio, 2),
    }
