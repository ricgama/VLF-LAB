"""Time code decoders, tested with bits received on 2 February 2011 (Portugal)."""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "labs"))

from utils import (  # noqa: E402
    carrier_envelope,
    decode_dcf77_bitstream,
    decode_msf_bitstream,
    extract_dcf77_bits_from_envelope,
    extract_msf_bits_from_envelope,
)


def _dcf77(minute, hour, z1, z2):
    """Build a DCF77 frame for Wednesday 2011-02-02."""
    bits = [0] * 59 + [None]
    bits[17], bits[18], bits[20] = z1, z2, 1
    fields = ((21, 7, minute), (29, 6, hour), (36, 6, 2), (42, 3, 3), (45, 5, 2), (50, 8, 11))
    for start, length, value in fields:
        weights = [1, 2, 4, 8, 10, 20, 40, 80][:length]
        for offset in range(length - 1, -1, -1):
            if value >= weights[offset]:
                bits[start + offset] = 1
                value -= weights[offset]
    for first, last, parity in ((21, 28, 28), (29, 35, 35), (36, 58, 58)):
        bits[parity] = sum(bits[first:last]) % 2
    return bits


def test_dcf77_winter_time_is_utc_plus_one():
    result = decode_dcf77_bitstream(_dcf77(28, 17, z1=0, z2=1))
    assert result["datetime"] == (2011, 2, 2, 17, 28)
    assert result["weekday"] == 3
    assert result["utc_offset_hours"] == 1
    assert all(result["parity"].values())


def test_dcf77_summer_time_is_utc_plus_two():
    assert decode_dcf77_bitstream(_dcf77(0, 12, z1=1, z2=0))["utc_offset_hours"] == 2


def test_recording_decodes_to_the_same_minute_on_msf_and_dcf77():
    x, fs = sf.read(ROOT / "labs/media/lab04/timesignals_20110202.wav")
    msf = extract_msf_bits_from_envelope(carrier_envelope(x, fs, 60000))
    dcf = extract_dcf77_bits_from_envelope(carrier_envelope(x, fs, 77500))
    first_msf = decode_msf_bitstream(msf[0][1], msf[0][2])
    first_dcf = decode_dcf77_bitstream(dcf[0][1])
    assert [int(v) for v in first_msf["datetime"]] == [11, 2, 2, 16, 28]
    assert [int(v) for v in first_dcf["datetime"]] == [2011, 2, 2, 17, 28]
    assert first_msf["minute_id_ok"] and all(first_msf["parity"].values())
    assert all(first_dcf["parity"].values())


def test_carrier_envelope_has_no_false_peak_at_the_start():
    fs = 192_000
    t = np.arange(fs) / fs
    signal = 0.5 + 0.01 * np.sin(2 * np.pi * 60_000 * t)  # a constant level hides the start
    envelope = carrier_envelope(signal, fs, 60_000)
    middle = np.median(envelope)
    assert abs(middle - 0.005) < 1e-4
    assert envelope.max() < 1.3 * middle
