"""Tests for the signal helpers in labs/utils.py used by Lab01 to Lab03."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "labs"))

from utils import (  # noqa: E402
    amplitude_spectrum,
    decode_morse,
    morse_audio,
    morse_keying,
    sine_wave,
)


def test_sine_wave_has_the_right_samples():
    t, wave = sine_wave(3, duration=1, sample_rate=8, amplitude=2)
    assert len(t) == 8
    assert np.allclose(wave, 2 * np.sin(2 * np.pi * 3 * t))


def test_spectrum_finds_the_frequencies_of_a_sum_of_waves():
    # the composite signal of Lab01: 200, 350 and 500 Hz
    t, a = sine_wave(200, 2, 1024, 1.5)
    _, b = sine_wave(350, 2, 1024, 2)
    _, c = sine_wave(500, 2, 1024, 0.5)
    freqs, amplitudes = amplitude_spectrum(a + b + c, 1024)
    peaks = sorted(freqs[np.argsort(amplitudes)[-3:]])
    assert np.allclose(peaks, [200, 350, 500])


def test_morse_timing_follows_itu():
    # E is one dot, T one dash (three dots); at 12 wpm a dot lasts 1.2 / 12 = 0.1 s
    e = morse_keying("E", wpm=12, rate=1000)
    t = morse_keying("T", wpm=12, rate=1000)
    assert e.sum() == 100
    assert t.sum() == 300


def test_morse_keying_round_trip():
    for wpm in (5, 15, 30):
        assert decode_morse(morse_keying("CQ DE SAQ 1922", wpm=wpm)) == "CQ DE SAQ 1922"


def test_morse_audio_stays_between_minus_one_and_one():
    sound = morse_audio("SOS", wpm=20, pitch=600, sample_rate=8000)
    assert np.max(np.abs(sound)) <= 1.0 + 1e-9
