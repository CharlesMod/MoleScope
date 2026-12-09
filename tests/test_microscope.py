"""Verify MoleScope Web Microscope binary packing, endpoints, and WebGL2 GLSL ES 3.00 shaders."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from molescope.microscope.server import DRUG_PRESETS, STATIC_DIR, MicroscopeAssets, run_translation_payload


def test_microscope_assets_pack_and_meta():
    assets = MicroscopeAssets()
    meta = json.loads(assets.meta_json)

    assert meta["provenance"]["source_id"] == "7K00"
    assert meta["provenance"]["shell_atom_count"] > 20_000
    assert meta["provenance"]["full_atom_count"] > 130_000
    assert len(meta["domains"]) == 4
    et = meta["exit_tunnel"]
    assert len(et["path"]) == 48
    assert et["length_a"] >= 80.0
    assert et["min_clearance_a"] >= 3.5, f"Exit tunnel clips 50S wall: min_clearance={et['min_clearance_a']} A"
    mach = meta["machinery"]
    for key in ("trna_at", "trna_a", "trna_ap", "trna_p", "trna_pe", "trna_e"):
        assert len(mach[key]) == 38
    for anchor in ("srl_pos", "l7l12_base", "l1_base", "a_loop_pos"):
        assert len(mach[anchor]) == 3
    assert len(mach["mrna_path"]) == 28
    # Verify real 7K00 30S 5' exit + 3' entry mRNA channels are clash-free and exit to open cytoplasm
    assert len(mach["mrna_channel"]) >= 32
    assert mach["mrna_channel_min_clr"] >= 3.2, f"mRNA channel clips 30S wall: {mach['mrna_channel_min_clr']} A"
    assert mach["mrna_channel"][0][3] >= 9.0, "mRNA 5' exit port not in open solvent"
    assert mach["mrna_channel"][-1][3] >= 9.0, "mRNA 3' entry port not in open solvent"
    assert 0.0 < mach["mrna_p_s"] < mach["mrna_a_s"] < mach["mrna_channel_len_a"]
    # Verify real 7K00 P-site tRNA 3'-CCA sits directly at the mouth of the 50S exit tunnel (< 3 A!)
    d_cca_tunnel = float(np.linalg.norm(np.array(mach["trna_p"][-1]) - np.array(et["path"][0][:3])))
    assert d_cca_tunnel < 3.0, f"Gap between P-tRNA 3'-CCA and 50S tunnel mouth: {d_cca_tunnel:.2f} A"

    # Verify exact 24-byte/atom (6 float32) packed binary layout
    shell_arr = np.frombuffer(assets.shell_bytes, dtype=np.float32).reshape(-1, 6)
    full_arr = np.frombuffer(assets.full_bytes, dtype=np.float32).reshape(-1, 6)
    assert len(shell_arr) == meta["provenance"]["shell_atom_count"]
    assert len(full_arr) == meta["provenance"]["full_atom_count"]
    assert np.all(np.isfinite(shell_arr))
    assert np.all(np.isfinite(full_arr))
    # All vdW radii strictly positive
    assert np.all(shell_arr[:, 3] > 0.5)
    assert np.all(full_arr[:, 3] > 0.5)

    # Verify hierarchical B3/h28 kinematics remain clash-free across the entire ratchet cycle
    from scipy.spatial import cKDTree

    kin = meta["kinematics"]
    doms = {d.name: d for d in assets.ribo.shell_domains}
    w50 = doms["50S"].pos_radius[:, :3] + doms["50S"].origin
    w30b = doms["30S_body"].pos_radius[:, :3] + doms["30S_body"].origin
    w30h = doms["30S_head"].pos_radius[:, :3] + doms["30S_head"].origin
    t50 = cKDTree(w50)

    def _rot(axis, ang):
        a = np.asarray(axis, dtype=np.float64)
        a /= np.linalg.norm(a)
        x, y, z = a
        c, s = np.cos(ang), np.sin(ang)
        t = 1.0 - c
        return np.array(
            [
                [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
            ]
        )

    piv_b3 = np.asarray(kin["pivot_b3"])
    ax_r = np.asarray(kin["axis_ratchet"])
    piv_n = np.asarray(kin["pivot_neck"])
    ax_n = np.asarray(kin["axis_neck"])

    for u in (0.0, 0.5, 1.0):
        Rb = _rot(ax_r, u * kin["ratchet_rad"])
        sep = ax_r * (u * kin["ratchet_sep_a"])
        b_pos = (w30b - piv_b3) @ Rb.T + piv_b3 + sep
        Rh = _rot(ax_n, u * kin["head_swivel_rad"])
        h_local = (w30h - piv_n) @ Rh.T + piv_n
        h_pos = (h_local - piv_b3) @ Rb.T + piv_b3 + sep

        c_b50 = int(np.sum(t50.query(b_pos, k=1)[0] < 2.0))
        c_h50 = int(np.sum(t50.query(h_pos, k=1)[0] < 2.0))
        assert c_b50 == 0, f"30S_body clashed with 50S at u={u}: {c_b50} atoms < 2.0 Å"
        assert c_h50 <= 1, f"30S_head clashed with 50S at u={u}: {c_h50} atoms < 2.0 Å"

    # Also verify real 4-PDB T7 DNA Replisome (1T7P + 6N7V + 1NUI + 1JE5) assets & clean fork separation
    rep_meta = json.loads(assets.replisome_meta_json)
    assert rep_meta["provenance"]["source_id"] == "1T7P + 6N7V + 1NUI + 1JE5"
    assert len(rep_meta["domains"]) == 6
    rep_arr = np.frombuffer(assets.replisome_bytes, dtype=np.float32).reshape(-1, 6)
    assert len(rep_arr) == rep_meta["provenance"]["full_atom_count"]
    assert len(rep_arr) > 20_000
    assert np.all(np.isfinite(rep_arr))
    # Verify Replicase (x < -20) and Helicase (x > +20) have a clear open replication fork between them
    pol_max_x = max(
        float((d.pos_radius[:, 0] + d.origin[0]).max()) for d in assets.replisome.domains[:2]
    )
    hel_min_x = min(
        float((d.pos_radius[:, 0] + d.origin[0]).min()) for d in assets.replisome.domains[2:4]
    )
    assert hel_min_x - pol_max_x >= 30.0, f"Fork gap too tight: {hel_min_x - pol_max_x:.1f} Å"


def test_webgl2_shaders_compile_cleanly():
    """Validate all 4 GLSL ES 3.00 shaders embedded in index.html using glslangValidator."""
    compiler = shutil.which("glslangValidator") or str(Path.home() / ".local/bin/glslangValidator")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    stage_pairs = [
        ("GEOM_VS", "GEOM_FS"),
        ("INST_VS", "GEOM_FS"),
        ("POST_VS", "POST_FS"),
    ]
    for vs_name, fs_name in stage_pairs:
        m_vs = re.search(rf"const {vs_name} = `([\s\S]*?)`;", html)
        m_fs = re.search(rf"const {fs_name} = `([\s\S]*?)`;", html)
        assert m_vs is not None and m_fs is not None
        vs_src = m_vs.group(1).strip() + "\n"
        fs_src = m_fs.group(1).strip() + "\n"
        assert vs_src.isascii() and fs_src.isascii(), f"Non-ASCII in {vs_name}/{fs_name}"
        with tempfile.TemporaryDirectory() as td:
            p_vs = Path(td) / "s.vert"
            p_fs = Path(td) / "s.frag"
            p_vs.write_text(vs_src, encoding="utf-8")
            p_fs.write_text(fs_src, encoding="utf-8")
            # -l performs full cross-stage ES 3.00 link validation (catches precision mismatches!)
            res = subprocess.run([compiler, "-l", str(p_vs), str(p_fs)], capture_output=True, text=True)
            assert res.returncode == 0, (
                f"GLSL ES 3.00 link error in {vs_name}+{fs_name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )


def test_ribosome_translation_api_presets():
    """Verify all 5 Phase 2 drug & thermodynamic presets return valid live microscope payloads."""
    for drug in DRUG_PRESETS:
        raw = run_translation_payload(drug=drug, seed=2026)
        data = json.loads(raw)
        assert data["drug"] == drug
        assert len(data["frames"]) >= 2
        assert data["ensemble"]["elongation_rate_aa_per_s"] > 0.0
        assert data["ensemble"]["gtp_per_aa"] >= 2.0
    wt = json.loads(run_translation_payload("none", seed=2026))
    fus = json.loads(run_translation_payload("fusidic", seed=2026))
    assert 12.0 <= wt["ensemble"]["elongation_rate_aa_per_s"] <= 22.0
    assert fus["ensemble"]["elongation_rate_aa_per_s"] < 1.0
