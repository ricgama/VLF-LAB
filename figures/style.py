"""Colours, paths and helpers shared by the figure scripts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "labs" / "media" / "lab04"
ASSETS = ROOT / "wiki" / "assets"
OUTPUT = ASSETS / "time-signals"
LANGUAGES = ("en", "pt")

NAVY = (0.098039, 0.098039, 0.439216)
RED = (0.6, 0.0, 0.0)

plt.rcParams["svg.hashsalt"] = "vlf-lab"  # same input, same SVG file


def _channel(dark, end_below, end_above):
    return (
        (0.0, 1.0, 1.0),
        (0.65, 1.0, 1.0),
        (0.7, 0.95, 0.95),
        (0.9, dark, dark),
        (1.0, end_below, end_above),
    )


# Palette of the original time-signal figures: white, navy, dark red
TIME_SIGNAL_CMAP = LinearSegmentedColormap(
    "vlf_time_signals",
    {
        "red": _channel(0.098039, 0.6, 0.0),
        "green": _channel(0.098039, 0.0, 0.0),
        "blue": _channel(0.439216, 0.0, 1.0),
    },
    256,
)


def spectrogram(signal, fs, window_s, overlap, fmin, fmax):
    """Return (times in s, frequencies in kHz, power in dB with shape freq x time)."""
    size = int(window_s * fs)
    step = size - int(overlap * size)
    window = np.hamming(size)
    scale = 2 / np.sqrt(size * np.dot(window, window))
    freqs = np.fft.rfftfreq(size, 1 / fs)
    band = (freqs >= fmin) & (freqs <= fmax)
    starts = range(0, len(signal) - size + 1, step)
    power = np.array([np.abs(np.fft.rfft(window * signal[i : i + size]))[band] for i in starts])
    times = (np.arange(len(power)) * step + size / 2) / fs
    return times, freqs[band] / 1000, 20 * np.log10(power.T * scale + 1e-12)


def show_spectrogram(ax, times, freqs, power):
    extent = (times[0], times[-1], freqs[0], freqs[-1])
    ax.imshow(
        power,
        cmap=TIME_SIGNAL_CMAP,
        extent=extent,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
    )


def save(fig, name, lang, suffix="png", folder="time-signals"):
    """Write wiki/assets/<folder>/<name>_<lang>.<suffix>."""
    path = ASSETS / folder / f"{name}_{lang}.{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"Date": None} if suffix == "svg" else None
    fig.savefig(path, bbox_inches="tight", dpi=200, metadata=metadata)
    plt.close(fig)
    print(path.relative_to(ROOT))
