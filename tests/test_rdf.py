"""Tests for the radio direction finding helpers of Lab06."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "labs"))

from utils import (  # noqa: E402
    calculate_azimuth,
    destination_point,
    great_circle_distance,
    loops_to_north_east,
    mean_bearing,
    watson_watt_bearing,
)


def wave(azimuth, phase=0.3):
    """Loop and E-field signals of a wave arriving from ``azimuth`` (degrees)."""
    a = np.radians(azimuth)
    h = np.exp(1j * phase)
    return h * np.cos(a), h * np.sin(a), h


@pytest.mark.parametrize("azimuth", [10, 60, 135, 200, 290, 350])
def test_watson_watt_without_e_field_is_modulo_180(azimuth):
    h_ns, h_ew, _ = wave(azimuth)
    assert watson_watt_bearing(h_ns, h_ew) == pytest.approx(azimuth % 180)


@pytest.mark.parametrize("azimuth", [10, 60, 135, 200, 290, 350])
def test_watson_watt_with_e_field_gives_full_bearing(azimuth):
    h_ns, h_ew, e = wave(azimuth)
    assert watson_watt_bearing(h_ns, h_ew, e) == pytest.approx(azimuth)


def test_loops_with_tilted_axes():
    azimuth = 92.2
    h = np.exp(0.5j)
    h_a = h * np.cos(np.radians(azimuth - 10))
    h_b = h * np.cos(np.radians(azimuth - 82))
    h_ns, h_ew = loops_to_north_east(h_a, h_b, 10, 82)
    assert watson_watt_bearing(h_ns, h_ew, h) == pytest.approx(azimuth)


def test_mean_bearing_across_north():
    assert min(mean_bearing([350, 10]), 360 - mean_bearing([350, 10])) == pytest.approx(0, abs=1e-9)
    assert mean_bearing([80, 100]) == pytest.approx(90)


def test_destination_point_round_trip():
    origin = (53.703, -2.072)
    target = destination_point(origin, 92.2, 700)
    assert great_circle_distance(origin, target) == pytest.approx(700, rel=1e-6)
    assert calculate_azimuth(origin, target) == pytest.approx(92.2, abs=0.01)
