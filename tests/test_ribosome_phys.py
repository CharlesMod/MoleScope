"""Phase 2 Quantitative Physiology, Conservation, Zarr v3 & RT-Core Calibration Suite.

Verifies the 7 quantitative E. coli 70S translation benchmarks at 37 C:
  1. Physiological elongation speed: 12-21 aa/s
  2. Hopfield-Ninio energy cost: strictly > 2.0 GTP/aa (2.005-2.25 GTP/aa)
  3. Native missense error rate: 1e-4 to 2e-3
  4. + Streptomycin: >= 10x jump in missense error rate
  5. + Fusidic acid: rate collapses < 1.0 aa/s & traps in POST_TRANSLOCATION
  6. + Chloramphenicol: rate collapses < 1.0 aa/s & traps in PEPTIDYL_TRANSFER
  7. + Low GTP / High GDP: > 5x thermodynamic slowdown
Plus:
  8. Exact integer nucleotide & stoichiometry conservation at every event boundary
  9. Versioned Zarr v3 save/load round-trip fidelity
 10. Real Vulkan RT-Core 7K00 A-site encounter capture calibration
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from molescope.kinetics import (
    ECOLI_TUFA_MRNA,
    ElongationState,
    PhysiologyConfig,
    RibosomeTranslationSim,
    calibrate_asite_capture_rt,
    measure_state_occupancy,
    run_ensemble_kinetics,
)
from molescope.schema import SCHEMA_VERSION, load_translation_zarr, save_translation_zarr


def test_physiological_wt_elongation_speed_energy_and_fidelity() -> None:
    """Benchmarks 1, 2, 3: 37 C E. coli speed, >2.0 GTP/aa proofreading tax, and 1e-4..2e-3 fidelity."""
    res = run_ensemble_kinetics(
        PhysiologyConfig(),
        n_replicas=256,
        codons_per_replica=120,
        seed=2026,
    )
    assert res["total_aa"] == 256 * 120
    # 1. Elongation rate: 12-21 aa/s at 37 C (Bremer & Dennis; Rodnina)
    assert 12.0 <= res["elongation_rate_aa_per_s"] <= 21.0, res
    # 2. Energy stoichiometry: strictly > 2.0 GTP/aa from kinetic proofreading rejections
    assert 2.005 <= res["gtp_per_aa"] <= 2.25, res
    assert res["total_rejections"] > 0
    # 3. Missense fidelity: 1e-4 .. 2e-3 (Hopfield-Ninio 2-stage proofreading)
    assert 1.0e-4 <= res["error_rate"] <= 2.0e-3, res


def test_streptomycin_induces_error_catastrophe() -> None:
    """Benchmark 4: Streptomycin destabilizes decoding discrimination (>= 10x error jump)."""
    wt = run_ensemble_kinetics(PhysiologyConfig(), n_replicas=256, codons_per_replica=120, seed=2026)
    strep = run_ensemble_kinetics(
        PhysiologyConfig(streptomycin=1.0),
        n_replicas=256,
        codons_per_replica=120,
        seed=2026,
    )
    assert strep["error_rate"] >= 10.0 * wt["error_rate"], (wt["error_rate"], strep["error_rate"])
    # Streptomycin also raises wasted proofreading GTP turnover
    assert strep["gtp_per_aa"] > wt["gtp_per_aa"]


def test_fusidic_acid_traps_post_translocation() -> None:
    """Benchmark 5: Fusidic acid collapses translation (< 1 aa/s) and traps EF-G.GDP state."""
    cfg = PhysiologyConfig(fusidic_acid=1.0)
    ens = run_ensemble_kinetics(cfg, n_replicas=128, codons_per_replica=20, seed=2026)
    occ = measure_state_occupancy(cfg, duration_s=4.0, n_replicas=64, seed=2026)
    assert ens["elongation_rate_aa_per_s"] < 1.0, ens
    assert occ["dominant_state"] == ElongationState.POST_TRANSLOCATION.name, occ
    assert occ["state_fractions"][ElongationState.POST_TRANSLOCATION.name] >= 0.80, occ


def test_chloramphenicol_traps_peptidyl_transfer() -> None:
    """Benchmark 6: Chloramphenicol blocks PTC (< 1 aa/s) and traps PEPTIDYL_TRANSFER state."""
    cfg = PhysiologyConfig(chloramphenicol=1.0)
    ens = run_ensemble_kinetics(cfg, n_replicas=128, codons_per_replica=20, seed=2026)
    occ = measure_state_occupancy(cfg, duration_s=4.0, n_replicas=64, seed=2026)
    assert ens["elongation_rate_aa_per_s"] < 1.0, ens
    assert occ["dominant_state"] == ElongationState.PEPTIDYL_TRANSFER.name, occ
    assert occ["state_fractions"][ElongationState.PEPTIDYL_TRANSFER.name] >= 0.75, occ


def test_low_gtp_high_gdp_thermodynamic_slowdown() -> None:
    """Benchmark 7: Low GTP / High GDP collapses elongation rate by > 5x."""
    wt = run_ensemble_kinetics(PhysiologyConfig(), n_replicas=128, codons_per_replica=60, seed=2026)
    starved = run_ensemble_kinetics(
        PhysiologyConfig(gtp_mm=0.05, gdp_mm=1.5),
        n_replicas=128,
        codons_per_replica=60,
        seed=2026,
    )
    assert starved["elongation_rate_aa_per_s"] < wt["elongation_rate_aa_per_s"] / 5.0, (wt, starved)


def test_exact_integer_conservation_at_every_event() -> None:
    """Benchmark 8: Zero phantom GTP/GDP/Pi across every single KMC event boundary."""
    sim = RibosomeTranslationSim(mrna=ECOLI_TUFA_MRNA, config=PhysiologyConfig(streptomycin=0.5), seed=42)
    for _ in range(400):
        ok = sim.step_event(record_frame=True)
        assert ok
        sim.ledger.assert_exact_conservation(sim.state)
    assert sim.ledger.aa_incorporated > 0
    assert sim.t_bio_s > 0.0
    # Verify monotonic biological time across all recorded frames and events
    t_frames = np.array([f["t_bio_s"] for f in sim.frames])
    assert np.all(np.diff(t_frames) >= 0.0)


def test_zarr_v3_translation_round_trip(tmp_path: Path) -> None:
    """Benchmark 9: Versioned Zarr v3 persistence preserves provenance, frames, events, and ledger."""
    sim = RibosomeTranslationSim(mrna=ECOLI_TUFA_MRNA, config=PhysiologyConfig(), seed=77)
    summary = sim.run_for_codons(target_aa=30)
    assert summary["aa_incorporated"] == 30

    zarr_path = tmp_path / "ribosome_7k00_run.zarr"
    save_translation_zarr(sim, zarr_path)
    loaded = load_translation_zarr(zarr_path)

    assert loaded["schema_version"] == SCHEMA_VERSION
    assert loaded["provenance"]["source_id"] == "7K00"
    assert loaded["provenance"]["resolution_a"] == 1.98
    assert loaded["mrna"] == sim.mrna
    assert loaded["summary"]["aa_incorporated"] == 30
    assert loaded["summary"]["gtp_consumed"] == sim.ledger.gtp_consumed
    assert len(loaded["frames"]["t_bio_s"]) == len(sim.frames)
    assert len(loaded["events"]["t_bio_s"]) == len(sim.events)
    assert np.allclose(loaded["frames"]["t_bio_s"][-1], sim.t_bio_s)


def test_rt_core_asite_capture_calibration() -> None:
    """Benchmark 10: Real Vulkan RT-Core 7K00 A-site vestibule docking grounds kinetics."""
    cal = calibrate_asite_capture_rt(n_probes=4096, seed=2026)
    assert cal["source_id"] == "7K00"
    assert cal["resolution_a"] == 1.98
    assert 0.0 < cal["accessible_encounter_frac"] < 1.0
    assert 0.5 <= cal["rt_capture_efficiency"] <= 1.5
    assert cal["gpu_query_ms"] >= 0.0
    # Feed real RT-Core capture factor into Rodnina kinetics and verify physiological stability
    res = run_ensemble_kinetics(
        PhysiologyConfig(rt_capture_efficiency=cal["rt_capture_efficiency"]),
        n_replicas=64,
        codons_per_replica=40,
        seed=2026,
    )
    assert res["elongation_rate_aa_per_s"] > 10.0
    assert res["gtp_per_aa"] >= 2.0
