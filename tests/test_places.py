"""Places, distances and sampling helpers of labs/utils.py."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "labs"))

from utils import (  # noqa: E402
    ALPHA_STATIONS,
    RECEIVING_SITES,
    TRANSMITTERS,
    alias_frequency,
    calculate_azimuth,
    distance_map,
    great_circle_distance,
)


def test_places_are_valid_coordinates():
    for places in (RECEIVING_SITES, TRANSMITTERS, ALPHA_STATIONS):
        for lat, lon in places.values():
            assert -90 <= lat <= 90
            assert -180 <= lon <= 180


def test_known_distances():
    # values printed by Lab02 and Lab05 since they were written
    viseu = RECEIVING_SITES["Viseu"]
    assert round(great_circle_distance(viseu, TRANSMITTERS["DHO38"])) == 1809
    assert round(calculate_azimuth(viseu, TRANSMITTERS["DHO38"])) == 35
    site = RECEIVING_SITES["São Cristóvão"]
    assert round(great_circle_distance(site, ALPHA_STATIONS["Krasnodar"])) == 3714


def test_distance_map_matches_single_distance():
    lat = np.array([[45.0, 60.0], [10.0, -30.0]])
    lon = np.array([[0.0, 30.0], [100.0, -60.0]])
    point = ALPHA_STATIONS["Novosibirsk"]
    grid = distance_map(point, lat, lon)
    for i in range(2):
        for j in range(2):
            expected = great_circle_distance(point, (lat[i, j], lon[i, j]))
            assert abs(grid[i, j] - expected) < 1e-6


def test_alias_frequency():
    assert alias_frequency(3, 8) == 3  # below half of the sampling rate: unchanged
    assert alias_frequency(8, 6) == 2  # the example of Lab01
    assert alias_frequency(5, 8) == 3
    assert alias_frequency(16, 8) == 0
    assert alias_frequency(23_400, 48_000) == 23_400
    assert alias_frequency(60_000, 48_000) == 12_000  # MSF recorded at 48 kHz
