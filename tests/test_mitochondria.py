"""Verify Phase 3B Full Double-Membrane Mitochondrion cryo-EM assembly and causal failure modes."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from molescope.mitochondria import (
    MITO_PERTURBATIONS,
    load_mitochondrial_crista,
    simulate_mitochondria_steady_state,
)


def test_mitochondrial_crista_cryoem_assembly():
    crista = load_mitochondrial_crista()
    assert len(crista.domains) == 14
    names = [d.name for d in crista.domains]
    assert names == [
        "Complex_I",
        "Complex_II",
        "Complex_III",
        "Complex_IV",
        "F0F1_Stator",
        "F0F1_Rotor",
        "TCA_Metabolon",
        "IMM_Bilayer",
        "OMM_VDAC1",
        "MnSOD_SOD2",
        "POLRMT_4BOC",
        "CypD_2Z6W",
        "mPTP_IMM_1OKC",
        "BAX_MOMP_4BD2",
    ]
    assert crista.total_source_atoms > 290_000

    # Verify strict non-overlapping X separation across CI -> CII -> CIII -> CIV -> F0F1
    boxes = {}
    for d in crista.domains[:5]:
        pts = d.pos_radius[:, :3] + d.origin
        assert np.all(np.isfinite(pts))
        boxes[d.name] = (float(pts[:, 0].min()), float(pts[:, 0].max()))
    assert boxes["Complex_I"][1] < boxes["Complex_II"][0]
    assert boxes["Complex_II"][1] < boxes["Complex_III"][0]
    assert boxes["Complex_III"][1] < boxes["Complex_IV"][0]
    assert boxes["Complex_IV"][1] < boxes["F0F1_Stator"][0]

    # Verify OMM sits cleanly above IMS complexes (>15 A clearance) and TCA metabolon sits cleanly in Matrix
    omm_pts = crista.domains[8].pos_radius[:, :3] + crista.domains[8].origin
    c4_pts = crista.domains[3].pos_radius[:, :3] + crista.domains[3].origin
    assert float(omm_pts[:, 1].min()) > float(c4_pts[:, 1].max()) + 15.0

    tca_pts = crista.domains[6].pos_radius[:, :3] + crista.domains[6].origin
    c1_pts = crista.domains[0].pos_radius[:, :3] + crista.domains[0].origin
    assert float(cKDTree(c1_pts).query(tca_pts)[0].min()) > 15.0


def test_mitochondrial_oxphos_causal_failure_modes():
    wt = simulate_mitochondria_steady_state("normal")
    st4 = simulate_mitochondria_steady_state("state4")
    mal = simulate_mitochondria_steady_state("malonate")
    uk = simulate_mitochondria_steady_state("uk5099")
    vdac = simulate_mitochondria_steady_state("vdac_closed")
    kcn = simulate_mitochondria_steady_state("cyanide")
    rot = simulate_mitochondria_steady_state("rotenone")
    oli = simulate_mitochondria_steady_state("oligomycin")
    fccp = simulate_mitochondria_steady_state("fccp")
    anox = simulate_mitochondria_steady_state("anoxia")

    # 1. Physiological State 3 OXPHOS: active MPC -> TCA -> CI/CII -> CIII -> CIV -> F0F1 -> ANT -> VDAC1
    assert 170.0 <= wt["pmf_mv"] <= 235.0
    assert wt["v_atp"] > 5.0
    assert wt["v_c2"] > 0.8
    assert wt["v_mpc"] > 0.8
    assert 1.6 <= wt["po_ratio"] <= 2.9

    # 2. State 4 (Low ADP): PMF hyperpolarizes & back-pressure throttles ETC + ATP synthesis
    assert st4["pmf_mv"] > wt["pmf_mv"] + 25.0
    assert st4["v_c4"] < wt["v_c4"] * 0.65
    assert st4["atp_pct"] > 90.0

    # 3. Malonate (blocks Complex II / TCA): Succinate piles up >90%, TCA stalls, NADH & PMF collapse!
    assert mal["succ_pct"] > 90.0
    assert mal["nadh_pct"] < 15.0
    assert mal["pmf_mv"] < 150.0

    # 4. UK5099 (blocks IMM MPC Pyruvate Carrier): Matrix Pyruvate drains <5%, TCA & NADH starve!
    assert uk["pyr_mat_pct"] < 5.0
    assert uk["nadh_pct"] < 10.0
    assert uk["pmf_mv"] < 155.0

    # 5. VDAC1 Closed (OMM closed): ATP backs up trapped inside IMS (>90%) & Matrix, choking F0F1!
    assert vdac["atp_ims_pct"] > 90.0
    assert vdac["atp_pct"] > 90.0
    assert vdac["v_atp"] < 1.5

    # 6. Cyanide (blocks CIV): upstream Cyt c & QH2 jam >95% reduced, PMF & ATP collapse
    assert kcn["cytc_red_pct"] > 95.0
    assert kcn["qh2_pct"] > 95.0
    assert kcn["pmf_mv"] < 120.0
    assert kcn["atp_pct"] < 25.0

    # 7. Rotenone (blocks CI): NADH piles up >90%, PMF drops
    assert rot["nadh_pct"] > 90.0
    assert rot["pmf_mv"] < 130.0

    # 8. Oligomycin (jams F0 rotor): PMF hyperpolarizes >250 mV, ATP crashes, ETC throttled!
    assert oli["pmf_mv"] > wt["pmf_mv"] + 30.0
    assert oli["v_atp"] < 0.3
    assert oli["atp_pct"] < 10.0
    assert oli["v_c4"] < wt["v_c4"] * 0.65

    # 9. FCCP (uncoupler): PMF collapses, ETC races FASTER than WT (uncoupled heat!), P/O crashes!
    assert fccp["pmf_mv"] < 100.0
    assert fccp["v_c4"] > wt["v_c4"] * 1.10
    assert fccp["po_ratio"] < 0.3

    # 10. Anoxia (0% O2): CIV flux == 0, Cyt c & QH2 saturate >95% reduced!
    assert anox["v_c4"] == 0.0
    assert anox["cytc_red_pct"] > 95.0
    assert anox["qh2_pct"] > 95.0

    # 11. PDH Block (Arsenite / CPI-613): Matrix Pyruvate piles up >90%, TCA/NADH/QH2/Cyt c/PMF/ATP collapse!
    pdh = simulate_mitochondria_steady_state("pdh_block")
    assert pdh["pyr_mat_pct"] > 90.0
    assert pdh["succ_pct"] < 5.0
    assert pdh["nadh_pct"] < 10.0
    assert pdh["qh2_pct"] < 10.0
    assert pdh["pmf_mv"] < 120.0
    assert pdh["atp_pct"] < 20.0

    # 12. Antimycin A (blocks Complex III Qi): explosive ROS burst -> overwhelms MnSOD -> mPTP opens & Cyt c escapes!
    anti = simulate_mitochondria_steady_state("antimycin")
    assert anti["ros_pct"] > 80.0
    assert anti["qh2_pct"] > 95.0
    assert anti["mptp_open_pct"] > 80.0
    assert anti["cytc_escaped_pct"] > 70.0

    # 13. Ca2+ Overload (VDAC1 -> MCU -> Matrix): snaps mPTP open -> PMF collapses & Cyt c escapes OMM!
    ca_ov = simulate_mitochondria_steady_state("ca_overload")
    assert ca_ov["mptp_open_pct"] > 80.0
    assert ca_ov["cytc_escaped_pct"] > 70.0
    assert ca_ov["pmf_mv"] < 80.0

    # 14. Ca2+ + Cyclosporin A (locks mPTP via CypD): Matrix Ca2+ climbs high, YET mPTP stays 0% & Cyt c stays sealed!
    csa = simulate_mitochondria_steady_state("csa_protect")
    assert csa["ca_mat_pct"] > 75.0
    assert csa["mptp_open_pct"] == 0.0
    assert csa["cytc_escaped_pct"] == 0.0
    assert csa["pmf_mv"] > 175.0

    # 15. Chloramphenicol (blocks 55S Mitoribosome 16S PTC) vs ATP-starved translation (Oligomycin / PDH):
    cap = simulate_mitochondria_steady_state("chloramphenicol")
    assert wt["v_mitoribo"] > 1.2
    assert cap["v_mitoribo"] < 0.1
    assert cap["pmf_mv"] > 180.0       # OXPHOS keeps running when only 55S is blocked!
    assert oli["v_mitoribo"] < 0.1     # Blocking F0F1 starves Matrix ATP -> halts 55S translation!
    assert pdh["v_mitoribo"] < 0.15    # Blocking PDH starves upstream fuel -> halts 55S translation!
    assert len(MITO_PERTURBATIONS) == 15
