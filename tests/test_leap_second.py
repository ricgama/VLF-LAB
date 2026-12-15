"""Tests for scripts/make_leap_second_wav.py and the leap-second recording."""

import bz2
import importlib.util
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location(
    "make_leap_second_wav", ROOT / "scripts" / "make_leap_second_wav.py"
)
leap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leap)


def _encode(samples):
    """Delta coding as in the Kamp recordings: 127 and -128 carry on into the next byte."""
    out, previous = [], 0
    for sample in samples:
        step = sample - previous
        while step >= 127:
            out.append(127)
            step -= 127
        while step <= -128:
            out.append(-128)
            step += 128
        out.append(step)
        previous = sample
    return np.array(out, np.int8).tobytes()


def test_delta_decode_handles_large_steps():
    samples = [0, 5, -3, 300, -400, 2047, -2048, 0]
    decoded, end = leap.delta_decode(_encode(samples))
    assert decoded.tolist() == samples
    assert end == 0


def test_delta_decode_continues_across_blocks():
    samples = list(range(0, 2000, 37)) + list(range(2000, -2000, -91))
    data = _encode(samples)
    first, running = leap.delta_decode(data[:50])
    second, _ = leap.delta_decode(data[50:], running)
    assert np.concatenate([first, second]).tolist() == samples


def test_read_samples_decompresses(tmp_path):
    samples = [int(v) for v in 1000 * np.sin(np.arange(5000) / 7)]
    path = tmp_path / "f0000000.dz2"
    path.write_bytes(bz2.compress(_encode(samples)))
    decoded = np.concatenate(list(leap.read_samples(path, block=1000)))
    assert decoded.astype(int).tolist() == samples


def test_recordings_have_the_expected_length_at_200_khz():
    for name, seconds in (("leap_second_20051231.wav", 120), ("leap_second_20081231.wav", 93)):
        audio, rate = sf.read(ROOT / "labs" / "media" / "lab04" / name)
        assert rate == 200_000
        assert abs(len(audio) / rate - seconds) < 0.01
