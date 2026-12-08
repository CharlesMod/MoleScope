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

    stage_map = {
        "GEOM_VS": "vert",
        "GEOM_FS": "frag",
        "POST_VS": "vert",
        "POST_FS": "frag",
    }
    for name, ext in stage_map.items():
        m = re.search(rf"const {name} = `([\s\S]*?)`;", html)
        assert m is not None, f"Missing shader {name} in index.html"
        src = m.group(1).strip() + "\n"
        # WebGL2 / ANGLE strictly requires GLSL ES 3.00 source (including comments) to be pure ASCII
        assert src.isascii(), f"Non-ASCII characters in WebGL2 shader {name} (rejected by ANGLE)"
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", mode="w", encoding="utf-8") as f:
            f.write(src)
            f.flush()
            res = subprocess.run([compiler, f.name], capture_output=True, text=True)
            assert res.returncode == 0, (
                f"GLSL ES 3.00 compile error in {name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
