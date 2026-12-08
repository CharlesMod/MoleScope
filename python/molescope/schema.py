"""Versioned Zarr v3 trajectory & thermodynamic event-ledger schema for MoleScope.

Shared across scales (Ribosome Teapot -> DNA Replisome -> Whole Mitochondrion):
  root.zarr/
    attrs: schema_version, provenance, config, summary
    frames/
      t_bio_s, state_id, codon_idx, ratchet_u, head_u, gtp_used, aa_count, errors, rejections
    events/
      t_bio_s, event_id, codon_idx, dg_kcal
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from molescope.kinetics import RibosomeTranslationSim

SCHEMA_VERSION = "molescope-zarr-v1"


def save_translation_zarr(sim: RibosomeTranslationSim, path: Path) -> Path:
    """Persist a completed RibosomeTranslationSim run into a clean Zarr v3 archive."""
    path = Path(path)
    root = zarr.open_group(store=str(path), mode="w")

    root.attrs["schema_version"] = SCHEMA_VERSION
    root.attrs["provenance"] = {
        "source_id": "7K00",
        "method": "ELECTRON MICROSCOPY",
        "resolution_a": 1.98,
        "model": "Rodnina 37C E. coli 70S Kinetic Proofreading",
    }
    root.attrs["mrna"] = sim.mrna
    root.attrs["config"] = asdict(sim.config)
    root.attrs["summary"] = sim.summary()

    # Frames group
    fg = root.create_group("frames")
    fr = sim.frames
    fg.create_array("t_bio_s", data=np.array([f["t_bio_s"] for f in fr], dtype=np.float64))
    fg.create_array("state_id", data=np.array([f["state_id"] for f in fr], dtype=np.uint8))
    fg.create_array("codon_idx", data=np.array([f["codon_idx"] for f in fr], dtype=np.int32))
    fg.create_array("ratchet_u", data=np.array([f["ratchet_u"] for f in fr], dtype=np.float32))
    fg.create_array("head_u", data=np.array([f["head_u"] for f in fr], dtype=np.float32))
    fg.create_array("gtp_used", data=np.array([f["gtp_used"] for f in fr], dtype=np.int32))
    fg.create_array("aa_count", data=np.array([f["aa_count"] for f in fr], dtype=np.int32))
    fg.create_array("errors", data=np.array([f["errors"] for f in fr], dtype=np.int32))
    fg.create_array("rejections", data=np.array([f["rejections"] for f in fr], dtype=np.int32))

    # Events group (append-only thermodynamic ledger)
    eg = root.create_group("events")
    ev = sim.events
    eg.create_array("t_bio_s", data=np.array([e["t_bio_s"] for e in ev], dtype=np.float64))
    eg.create_array("event_id", data=np.array([e["event_id"] for e in ev], dtype=np.uint8))
    eg.create_array("codon_idx", data=np.array([e["codon_idx"] for e in ev], dtype=np.int32))
    eg.create_array("dg_kcal", data=np.array([e["dg_kcal"] for e in ev], dtype=np.float32))

    return path


def load_translation_zarr(path: Path) -> dict[str, Any]:
    """Read back a MoleScope Zarr v3 translation archive."""
    root = zarr.open_group(store=str(path), mode="r")
    fg = root["frames"]
    eg = root["events"]
    return {
        "schema_version": root.attrs["schema_version"],
        "provenance": dict(root.attrs["provenance"]),
        "mrna": root.attrs["mrna"],
        "config": dict(root.attrs["config"]),
        "summary": dict(root.attrs["summary"]),
        "frames": {k: np.asarray(fg[k][:]) for k in fg.array_keys()},
        "events": {k: np.asarray(eg[k][:]) for k in eg.array_keys()},
    }
