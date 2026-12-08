"""Tests for the real 4-PDB T7 DNA Replisome (1T7P + 6N7V + 1NUI + 1JE5)."""

from __future__ import annotations

import numpy as np

from molescope.replisome import load_t7_replisome


def test_t7_replisome_four_pdb_assembly() -> None:
    rep = load_t7_replisome()
    names = [d.name for d in rep.domains]
    assert names == [
        "Pol_Palm_Clamp",
        "Pol_Fingers",
        "Helicase_ACE",
        "Helicase_BDF",
        "Pol_Exo_3to5",
        "Primase_1NUI_SSB_1JE5",
    ]
    assert rep.total_source_atoms > 20_000

    # Verify real 1T7P Pol -> Exo separation (~35-45 A, classic T7/Klenow geometry)
    d_exo = float(np.linalg.norm(rep.exo_site_center - rep.active_site_center))
    assert 30.0 <= d_exo <= 48.0, f"Unexpected Pol-to-Exo distance: {d_exo:.1f} A"

    # Verify Helicase ahead of Polymerase along +X
    assert rep.helicase_center[0] - rep.active_site_center[0] > 90.0
    # Verify Primase (1NUI) & SSB (1JE5) sit along the displaced lagging-strand arch (y > 40 A)
    assert rep.primase_site_center[1] > 40.0
    assert rep.ssb_center[1] > 50.0
