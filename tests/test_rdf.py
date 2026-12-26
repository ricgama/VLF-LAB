"""Tests for the radio direction finding helpers of Lab06."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent / "labs"))

from utils import (  # noqa: E402
    RECEIVING_SITES,
    TRANSMITTERS,
    calculate_azimuth,
    carrier_power,
    destination_point,
    four_position_bearing,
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


@pytest.mark.parametrize("azimuth", [0, 20, 45, 80, 90, 110, 160])
def test_four_positions_give_the_bearing(azimuth):
    powers = [np.cos(np.radians(azimuth - axis)) ** 2 for axis in (0, 45, 90, 135)]
    assert four_position_bearing(*powers) == pytest.approx(azimuth)
    opposite = [np.cos(np.radians(azimuth + 180 - axis)) ** 2 for axis in (0, 45, 90, 135)]
    assert four_position_bearing(*opposite) == pytest.approx(azimuth)


def test_carrier_power_grows_with_the_square_and_ignores_noise():
    fs = 48000
    t = np.arange(4 * fs) / fs
    noise = np.random.default_rng(1).normal(0, 0.1, len(t))
    one, two = (carrier_power(k * np.sin(2 * np.pi * 20270 * t) + noise, fs, 20270) for k in (1, 2))
    assert len(one) == 4
    assert np.mean(two) / np.mean(one) == pytest.approx(4, rel=0.02)
    assert abs(np.mean(carrier_power(noise, fs, 20270))) < 0.01 * np.mean(one)


def test_avelinha_recordings_point_to_the_transmitters():
    import soundfile as sf

    folder = Path(__file__).parent.parent / "labs" / "media" / "lab06"
    signals = [
        sf.read(folder / f"loop_{axis}_avelinha_20110225.wav")
        for axis in ("ns", "nesw", "ew", "nwse")
    ]
    frequencies = {"GBZ": 19580, "ICV": 20270, "FTA": 20900, "HWU": 21750, "DHO38": 23400}
    for name, freq in frequencies.items():
        powers = [carrier_power(x, fs, freq).mean() for x, fs in signals]
        true = calculate_azimuth(RECEIVING_SITES["Avelinha"], TRANSMITTERS[name])
        assert four_position_bearing(*powers) == pytest.approx(true, abs=6)


def test_todmorden_measures_gqd_at_the_frequency_of_hwu():
    signal, fs = sf.read(
        Path(__file__).parent.parent / "labs/media/lab06/rdf_todmorden_20120220.wav"
    )
    size = fs // 10
    k = round(21_750 * size / fs)
    pieces = signal[: len(signal) // size * size].reshape(-1, size, 3)
    spectra = np.fft.rfft(pieces * np.hanning(size)[None, :, None], axis=1)[:, k]
    h_ns, h_ew = loops_to_north_east(spectra[:, 1], spectra[:, 0], 10, 82)
    measured = mean_bearing(watson_watt_bearing(h_ns, h_ew, spectra[:, 2]))
    site = RECEIVING_SITES["Todmorden"]
    assert abs(measured - calculate_azimuth(site, TRANSMITTERS["GQD"])) < 3
    assert abs(measured - calculate_azimuth(site, TRANSMITTERS["HWU"])) > 150
