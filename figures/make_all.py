"""Rebuild every figure: ``uv run python figures/make_all.py``."""

import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent

for script in (
    "banner.py",
    "diagrams.py",
    "recordings.py",
    "station_map.py",
    "station_maps.py",
    "vlf_intro.py",
    "alpha.py",
    "hyperbolic.py",
    "loran.py",
    "rdl.py",
    "rdf.py",
    "four_positions.py",
):
    runpy.run_path(str(HERE / script), run_name="__main__")
