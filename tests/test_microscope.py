"""Verify MoleScope Web Microscope binary packing, endpoints, and WebGL2 GLSL ES 3.00 shaders."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from molescope.microscope.server import STATIC_DIR, MicroscopeAssets


def test_microscope_assets_pack_and_meta():
    assets = MicroscopeAssets()
    meta = json.loads(assets.meta_json)

    assert meta["provenance"]["source_id"] == "7K00"
    assert meta["provenance"]["shell_atom_count"] > 20_000
    assert meta["provenance"]["full_atom_count"] > 130_000
    assert len(meta["domains"]) == 4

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


def test_webgl2_shaders_compile_cleanly():
    """Validate all 4 GLSL ES 3.00 shaders embedded in index.html using glslangValidator."""
    compiler = shutil.which("glslangValidator") or str(Path.home() / ".local/bin/glslangValidator")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    stage_pairs = [
        ("GEOM_VS", "GEOM_FS"),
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
