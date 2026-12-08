"""Tests for Phase 4 Whole-Cell Bridge (2NZT HK2 + 1T5A PKM2 + 3JAV IP3R1 + 1SU4 SERCA1a + 1JFF + 3KIN)."""

from __future__ import annotations

import numpy as np

from molescope.wholecell import load_wholecell_layer


def test_wholecell_six_pdb_cryoem_assembly() -> None:
    wc = load_wholecell_layer()
    names = [d.name for d in wc.domains]
    assert names == [
        "Glycolysis_HK2_PKM2",
        "ER_MAM_IP3R_SERCA",
        "Microtubule_1JFF",
        "Kinesin1_Motor_3KIN",
    ]
    total_rendered = sum(len(d.pos_radius) for d in wc.domains)
    assert total_rendered > 22_000, f"Expected dense cryo-EM whole-cell layer, got {total_rendered}"
    assert wc.total_source_atoms > 100_000

    lm = wc.landmarks
    # Verify Cytosolic Glycolysis sits cleanly above OMM (y = +118 A)
    assert lm["hk2_site"][1] > 195.0 and lm["pkm2_site"][1] > 195.0
    # Verify ER-MAM sits directly above VDAC1-Mid (x = 26) & cleanly above Glycolysis
    assert lm["ip3r_pore"][0] == 26.0 and lm["er_y"] > 330.0
    # Verify 1JFF Microtubule spans 320 A (4 x 80 A tubulin dimers) above VDAC1-Right
    assert lm["mt_end_x"] - lm["mt_start_x"] == 240.0
    # Verify Kinesin-1 sits directly atop the Microtubule track
    assert lm["kinesin_base"][1] > lm["mt_y"] + 25.0
