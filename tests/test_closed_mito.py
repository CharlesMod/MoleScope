"""Verify Stage A Closed 3D Biochemical Mitochondrion (29 real PDBs + closed stoichiometry)."""

from __future__ import annotations

import numpy as np

from molescope.closed_mito import (
    IMM_ABC,
    OMM_ABC,
    load_closed_mitochondrion,
    simulate_closed_mito_steady_state,
)


def test_closed_mitochondrion_29_pdb_assembly():
    cm = load_closed_mitochondrion()
    assert len(cm.domains) == 14
    assert len(cm.ribo55s_domains) == 2
    assert cm.total_source_atoms > 390_000

    names = [d.name for d in cm.domains]
    assert names == [
        "Complex_I",
        "Complex_II",
        "Complex_III",
        "Complex_IV",
        "F0F1_Stator",
        "F0F1_Rotor",
        "TCA_8Step",
        "IMM_Closed",
        "OMM_Closed",
        "ROS_MnSOD_PRDX3",
        "mtDNA_POLRMT",
        "CypD_2Z6W",
        "mPTP_IMM_1OKC",
        "BAX_MOMP_4BD2",
    ]
    assert [r.name for r in cm.ribo55s_domains] == ["39S_LSU", "28S_SSU"]

    # Verify closed 3D OMM surrounds IMM on all 6 cardinal sides (+X, -X, +Y, -Y, +Z, -Z)
    omm = cm.domains[8].pos_radius[:, :3]
    imm = cm.domains[7].pos_radius[:, :3]
    assert np.all(np.isfinite(omm)) and np.all(np.isfinite(imm))
    for axis in range(3):
        assert float(omm[:, axis].max()) > float(imm[:, axis].max()) + 35.0
        assert float(omm[:, axis].min()) < float(imm[:, axis].min()) - 35.0

    # Verify real Human 55S Mitoribosome (3J9M) is 100% enclosed inside the closed IMM ellipsoid
    for rd in cm.ribo55s_domains:
        pts = rd.pos_radius[:, :3] + rd.origin
        ell = np.sqrt((pts[:, 0] / IMM_ABC[0]) ** 2 + (pts[:, 1] / IMM_ABC[1]) ** 2 + (pts[:, 2] / IMM_ABC[2]) ** 2)
        assert float(ell.max()) < 1.0, f"{rd.name} protrudes outside IMM ellipsoid: {ell.max():.3f}"

    # Verify all 8 TCA + PDH + PiC + NNT + PRDX3 + TOM40 landmarks exist
    for key in (
        "pdh_site", "cs_site", "acon_site", "idh_site", "ogdh_site", "suclg_site", "fum_site", "mdh_site",
        "mpc_pore", "pic_pore", "ant_pore", "mcu_pore", "nclx_pore", "nnt_pore", "oxa1l_pore",
        "tom40_pore", "mnsod_site", "prdx3_site", "polrmt_site", "nucleoid_site", "ribo55s_origin",
    ):
        assert key in cm.landmarks, f"Missing closed mitochondrion landmark: {key}"
    assert len(cm.landmarks["vdacs"]) == 16
    assert len(cm.landmarks["ants"]) == 12
    assert len(cm.landmarks["pics"]) == 4
    assert len(cm.landmarks["tim23s"]) == 2
    assert len(cm.landmarks["tom40s"]) == 3
    assert len(cm.factor_domains) == 4
    assert [f.name for f in cm.factor_domains] == [
        "HSP60_HSP10_4PJ1",
        "mtEF_Tu_1D2E",
        "mtEF_G1_4MYT",
        "TRX2_1UVZ",
    ]
    assert len(cm.landmarks["stoich_tm_init"]) == 18
    assert len(cm.landmarks["stoich_mat_init"]) == 22
    assert cm.total_source_atoms > 550_000


def test_closed_mitochondrion_stoichiometric_perturbations():
    wt = simulate_closed_mito_steady_state("wt")
    mer = simulate_closed_mito_steady_state("mersalyl")
    fac = simulate_closed_mito_steady_state("fluoroacetate")
    oli = simulate_closed_mito_steady_state("oligomycin")
    ca = simulate_closed_mito_steady_state("ca_overload")
    stv = simulate_closed_mito_steady_state("starved")

    # WT: high PMF, healthy Matrix Pi, active ATP & CO2 production
    assert wt["pmf_mv"] > 180.0
    assert wt["pi_matrix_pct"] > 50.0
    assert wt["atp_rate"] > 0.7
    assert wt["co2_rate"] > 0.35

    # Mersalyl (blocks 6GCI PiC): Matrix Pi drains -> F0F1 ATP synthesis starves despite high PMF!
    assert mer["pi_matrix_pct"] < 5.0
    assert mer["atp_rate"] < 0.1
    assert mer["pmf_mv"] > 210.0

    # Fluoroacetate (blocks 1B0J Aconitase): Citrate backs up to ~100%, NADH & ATP collapse!
    assert fac["citrate_pct"] > 95.0
    assert fac["nadh_pct"] < 15.0
    assert fac["atp_rate"] < wt["atp_rate"] * 0.4

    # Oligomycin: PMF hyperpolarizes, ATP synthesis halts
    assert oli["pmf_mv"] > 220.0
    assert oli["atp_rate"] < 0.08

    # Ca2+ Overload: 2Z6W CypD snaps mPTP open -> PMF collapses
    assert ca["mptp_open"] >= 0.95
    assert ca["pmf_mv"] < 20.0
    assert ca["atp_rate"] == 0.0

    # Fuel-Depleted Bath (0 Pyruvate): Citrate, NADH, CO2 & ATP all drop to 0
    assert stv["citrate_pct"] == 0.0
    assert stv["nadh_pct"] == 0.0
    assert stv["co2_rate"] == 0.0
    assert stv["atp_rate"] == 0.0
