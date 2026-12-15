"""Tests for the Loran-C pulse-group helpers of Lab05."""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent / "labs"))

from utils import LORAN_CHAINS, LORAN_STATIONS, find_pulse_group, fold_cycles  # noqa: E402

EIGHT = [0, 100, 200, 300, 400, 500, 600, 700]
NINE = EIGHT + [900]


def test_fold_cycles_averages_whole_pieces():
    x = np.tile([1.0, 2.0, 3.0], 4)
    x = np.append(x, [99.0])  # incomplete piece, dropped
    assert np.allclose(fold_cycles(x, 3), [1.0, 2.0, 3.0])


def test_fold_cycles_lowers_noise():
    rng = np.random.default_rng(1)
    noise = rng.normal(size=100 * 1000)
    assert np.std(fold_cycles(noise, 1000)) < 0.15  # about 1 / sqrt(100)


def _cycle(groups, n=7000):
    folded = np.zeros(n)
    for start, offsets, level in groups:
        folded[(start + np.asarray(offsets)) % n] = level
    return folded


def test_find_pulse_group_prefers_complete_group():
    # a strong secondary (8 pulses) and a weak master (9 pulses)
    folded = _cycle([(1000, EIGHT, 10.0), (4000, NINE, 1.0)])
    start, score = find_pulse_group(folded, NINE)
    assert start == 4000
    assert score == 1.0
    start, _ = find_pulse_group(folded, EIGHT)
    assert start == 1000


def test_find_pulse_group_window_and_wrap():
    folded = _cycle([(6800, EIGHT, 5.0), (2000, EIGHT, 9.0)])
    start, _ = find_pulse_group(folded, EIGHT, start=6500, length=600)
    assert start == 6800  # its pulses wrap past the end of the cycle


def test_find_pulse_group_tolerates_small_shifts():
    offsets = [0, 101, 199, 300, 402, 500, 598, 700]
    folded = _cycle([(3000, offsets, 2.0)])
    start, score = find_pulse_group(folded, EIGHT)
    assert abs(start - 3000) <= 2
    assert score == 2.0


def test_loran_chains_use_known_stations():
    for chain in LORAN_CHAINS.values():
        assert set(chain) <= set(LORAN_STATIONS)
        assert min(chain.values()) == 0  # the master


def test_loran_recording_is_30_s_at_250_khz():
    info = sf.info(
        Path(__file__).parent.parent / "labs" / "media" / "lab05" / "loran_c_20060101.wav"
    )
    assert info.samplerate == 250_000
    assert abs(info.duration - 30) < 0.01
