"""Generate the Lab01 sounds: telephone tones and a picture hidden in a spectrogram."""

from pathlib import Path

import numpy as np
import soundfile as sf
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

OUTPUT = Path(__file__).resolve().parent.parent / "labs" / "media" / "lab01"

# Each telephone key is the sum of a row tone and a column tone (Hz)
ROWS = (697, 770, 852, 941)
COLUMNS = (1209, 1336, 1477)
KEYPAD = ("123", "456", "789", "*0#")


def dtmf(digits, fs=8000, duration=0.1):
    """Telephone tones, each followed by a silence of the same duration."""
    time = np.arange(int(duration * fs)) / fs
    parts = []
    for digit in digits:
        row = next(i for i, keys in enumerate(KEYPAD) if digit in keys)
        column = KEYPAD[row].index(digit)
        tone = np.sin(2 * np.pi * ROWS[row] * time) + np.sin(2 * np.pi * COLUMNS[column] * time)
        parts += [0.4 * tone, np.zeros_like(time)]
    return np.concatenate(parts), fs


def hidden_picture(text="VLF", fs=44100, duration=9.0, low=1000, high=16000):
    """
    Sound whose spectrogram shows a word.

    Every row of the picture is a sine wave with its own frequency, switched on
    where the picture is dark. The frequencies are spaced logarithmically, so the
    letters keep their shape on a logarithmic frequency axis.
    """
    rows, columns = 90, 360
    letters = TextPath(
        (0, 0), text, size=1, prop=FontProperties(family="DejaVu Sans", weight="bold")
    )
    box = letters.get_extents()
    letters = letters.transformed(
        Affine2D()
        .translate(-box.x0, -box.y0)
        .scale(columns * 0.8 / box.width, rows * 0.8 / box.height)
        .translate(columns * 0.1, rows * 0.1)
    )
    x, y = np.meshgrid(np.arange(columns) + 0.5, np.arange(rows) + 0.5)
    picture = letters.contains_points(np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape)

    time = np.arange(int(duration * fs)) / fs
    column = np.minimum((time / duration * columns).astype(int), columns - 1)
    ramp = np.ones(int(0.01 * fs))
    random = np.random.default_rng(1)  # same file every time
    signal = np.zeros_like(time)
    for row, frequency in enumerate(np.geomspace(low, high, rows)):
        if not picture[row].any():
            continue
        switch = np.convolve(picture[row][column], ramp / len(ramp), mode="same")
        signal += switch * np.sin(2 * np.pi * frequency * time + random.uniform(0, 2 * np.pi))
    signal *= 0.8 / np.abs(signal).max()
    signal += random.normal(0, 1e-4, len(signal))  # no exact silence: log of zero
    return np.column_stack([signal, signal]), fs


if __name__ == "__main__":
    for name, (signal, fs) in (
        ("dtmf_sequence", dtmf("15924")),
        ("hidden_image", hidden_picture()),
    ):
        sf.write(OUTPUT / f"{name}.wav", signal, fs, subtype="PCM_16")
        print(OUTPUT / f"{name}.wav")
