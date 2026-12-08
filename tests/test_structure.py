"""Verify real 2.0 Å cryo-EM E. coli 70S ribosome (7K00) ingestion and Shell/Pocket BLAS pruning."""

import numpy as np
from molescope.structure import load_ribosome_7k00


def test_7k00_provenance_and_shell_pocket_pruning():
    ribo = load_ribosome_7k00()

    # Tier 0: provenance
    assert ribo.provenance.source_id == "7K00"
    assert "ELECTRON MICROSCOPY" in ribo.provenance.method.upper()
    assert ribo.provenance.resolution_a is not None
    assert ribo.provenance.resolution_a <= 2.5

    # Real 70S ribosome has ~140k-155k heavy atoms
    n_full = len(ribo.full_atoms.pos_radius)
    assert 130_000 <= n_full <= 170_000

    # Articulated domains present: 50S, 30S_body, 30S_head, tRNA_mRNA
    names = [d.name for d in ribo.shell_domains]
    assert "50S" in names and "30S_body" in names and "30S_head" in names

    # Surface pruning should drop a large fraction of buried core atoms while retaining pocket
    n_pruned = sum(len(d.pos_radius) for d in ribo.shell_domains)
    assert 0.15 * n_full <= n_pruned <= 0.75 * n_full

    # Active-site pocket (A-site + PTC + exit tunnel) has real atoms and physically separated sites
    n_pocket = len(ribo.pocket.pos_radius)
    assert 2_000 <= n_pocket <= 25_000
    dc_to_ptc = float(np.linalg.norm(ribo.ptc_center - ribo.a_site_center))
    # Known biological distance between decoding center (A1492) and PTC (A2451): ~65-80 Å
    assert 50.0 <= dc_to_ptc <= 95.0
