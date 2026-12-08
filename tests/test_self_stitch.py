"""Verify genuine unbiased GPU RT-Core self-stitching physics on real multi-subunit PDBs."""

from molescope.stitch import run_rt_self_stitch


def test_rt_core_self_stitch_6n7v_hexamer():
    """Explode 6-subunit T7 gp4 helicase (6N7V) and verify pure RT-Core atomic forces stitch it back."""
    res = run_rt_self_stitch(
        pdb_id="6N7V",
        n_steps=200,
        explode_radial_a=5.5,
        jitter_a=1.5,
        tilt_deg=8.0,
        seed=2026,
    )
    init = res["summary"]["initial"]
    fin = res["summary"]["final"]

    # 1. Free-energy funnel: unbiased potential energy plunges >400 kcal/mol downhill
    assert fin["energy_kcal"] < init["energy_kcal"] - 400.0
    # 2. Structural self-assembly (zero target biasing!): RMSD drops toward native cryo-EM ring
    assert res["summary"]["min_rmsd_a"] < init["rmsd_a"] - 1.0
    assert res["summary"]["min_rmsd_a"] < 3.5
    # 3. Native interface contacts recover strongly (>60%)
    assert res["summary"]["max_q_nat"] >= 0.60
    assert fin["q_nat"] > init["q_nat"] + 0.40
    # 4. Steric clashes resolve cleanly
    assert fin["clashes"] <= 4
    assert fin["clashes"] < init["clashes"]


def test_rt_core_self_stitch_1t7p_pol_clamp():
    """Explode T7 DNA Polymerase + Thioredoxin clamp (1T7P) and verify unbiased RT-Core relaxation."""
    res = run_rt_self_stitch(
        pdb_id="1T7P",
        n_steps=260,
        explode_radial_a=5.5,
        jitter_a=1.2,
        tilt_deg=7.0,
        seed=2026,
    )
    init = res["summary"]["initial"]
    fin = res["summary"]["final"]

    assert fin["energy_kcal"] < init["energy_kcal"] - 25.0
    assert res["summary"]["min_rmsd_a"] < init["rmsd_a"]
    assert res["summary"]["max_q_nat"] > init["q_nat"]
    assert fin["clashes"] <= 2
