"""Verify Phase 3 Mitochondrial Crista cryo-EM assembly and causal OXPHOS failure modes."""

from __future__ import annotations

import numpy as np

from molescope.mitochondria import (
    MITO_PERTURBATIONS,
    load_mitochondrial_crista,
    simulate_mitochondria_steady_state,
)


def test_mitochondrial_crista_cryoem_assembly():
    crista = load_mitochondrial_crista()
    assert len(crista.domains) == 6
    names = [d.name for d in crista.domains]
    assert names == ["Complex_I", "Complex_III", "Complex_IV", "F0F1_Stator", "F0F1_Rotor", "IMM_Bilayer"]
    assert crista.total_source_atoms > 80_000

    # Verify non-overlapping X separation across CI -> CIII -> CIV -> F0F1
    boxes = {}
    for d in crista.domains[:4]:
        pts = d.pos_radius[:, :3] + d.origin
        assert np.all(np.isfinite(pts))
        boxes[d.name] = (float(pts[:, 0].min()), float(pts[:, 0].max()))
    assert boxes["Complex_I"][1] < boxes["Complex_III"][0]
    assert boxes["Complex_III"][1] < boxes["Complex_IV"][0]
    assert boxes["Complex_IV"][1] < boxes["F0F1_Stator"][0]


def test_mitochondrial_oxphos_causal_failure_modes():
    wt = simulate_mitochondria_steady_state("normal")
    st4 = simulate_mitochondria_steady_state("state4")
    kcn = simulate_mitochondria_steady_state("cyanide")
    rot = simulate_mitochondria_steady_state("rotenone")
    oli = simulate_mitochondria_steady_state("oligomycin")
    fccp = simulate_mitochondria_steady_state("fccp")
    anox = simulate_mitochondria_steady_state("anoxia")

    # 1. Physiological State 3 OXPHOS: strong PMF, active ETC, high ATP synthesis & P/O ~ 2.0-2.5
    assert 170.0 <= wt["pmf_mv"] <= 235.0
    assert wt["v_atp"] > 4.0
    assert 1.8 <= wt["po_ratio"] <= 2.8

    # 2. State 4 (Low ADP): PMF hyperpolarizes & back-pressure throttles ETC + ATP synthesis
    assert st4["pmf_mv"] > wt["pmf_mv"] + 25.0
    assert st4["v_c4"] < wt["v_c4"] * 0.65
    assert st4["atp_pct"] > 90.0

    # 3. Cyanide (blocks CIV): upstream Cyt c & QH2 jam >95% reduced, PMF & ATP collapse
    assert kcn["cytc_red_pct"] > 95.0
    assert kcn["qh2_pct"] > 95.0
    assert kcn["pmf_mv"] < 120.0
    assert kcn["atp_pct"] < 25.0

    # 4. Rotenone (blocks CI): downstream QH2 & Cyt c drain <5% reduced, PMF & ATP collapse
    assert rot["qh2_pct"] < 5.0
    assert rot["cytc_red_pct"] < 5.0
    assert rot["pmf_mv"] < 120.0

    # 5. Oligomycin (jams F0 rotor): PMF hyperpolarizes >250 mV, ATP crashes, ETC throttled!
    assert oli["pmf_mv"] > wt["pmf_mv"] + 30.0
    assert oli["v_atp"] < 0.3
    assert oli["atp_pct"] < 10.0
    assert oli["v_c4"] < wt["v_c4"] * 0.65

    # 6. FCCP (uncoupler): PMF collapses, ETC races FASTER than WT (uncoupled heat!), P/O crashes!
    assert fccp["pmf_mv"] < 100.0
    assert fccp["v_c4"] > wt["v_c4"] * 1.4
    assert fccp["po_ratio"] < 0.3

    # 7. Anoxia (0% O2): CIV flux == 0, Cyt c & QH2 saturate >95% reduced!
    assert anox["v_c4"] == 0.0
    assert anox["cytc_red_pct"] > 95.0
    assert anox["qh2_pct"] > 95.0
    assert len(MITO_PERTURBATIONS) == 7
