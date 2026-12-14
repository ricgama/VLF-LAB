"""Morse decoding of frequency shift keyed (FSK) signals in labs/utils.py."""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "labs"))

from utils import MORSE_CODE, decode_morse, fsk_marks  # noqa: E402

RATE = 8000
DOT = 0.07


def fsk(text, mark=1200.0, space=1100.0):
    """Synthesise Morse text as FSK, with continuous phase."""
    letters = {v: k for k, v in MORSE_CODE.items()}
    keyed = [False] * 7
    for word in text.split():
        for letter in word:
            for sign in letters[letter]:
                keyed += [True] * (1 if sign == "." else 3) + [False]
            keyed += [False] * 2
        keyed += [False] * 4
    down = np.repeat(keyed, int(DOT * RATE))
    freq = np.where(down, mark, space)
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    noise = np.random.default_rng(0).normal(0, 0.3, len(phase))
    return np.sin(phase) + noise


def test_decode_synthetic_fsk():
    signal = fsk("XXX RDL 78309 K")
    keyed = fsk_marks(signal, RATE, mark=1200.0, space=1100.0)
    assert decode_morse(keyed) == "XXX RDL 78309 K"


def test_decode_recording():
    signal, sample_rate = sf.read(ROOT / "labs/media/lab03/rdl_20110630.wav")
    keyed = fsk_marks(signal, sample_rate, mark=21135.0, space=21061.0)
    text = decode_morse(keyed)
    assert text.startswith("XXX XXX RDL RDL 78309 93931 NANOSNIK 6424 5988 K")
