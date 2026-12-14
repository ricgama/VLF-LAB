"""Figures of the Russian Alpha (RSDN-20) navigation signals.

They follow the figures of T. Jacobsen, "The Russian VLF Navaid System, Alpha,
RSDN-20" (vlf.it, 2000), made here from ``labs/media/lab05/alpha_20110202.wav``.
"""

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import soundfile as sf
from style import LANGUAGES, NAVY, RED, ROOT, TIME_SIGNAL_CMAP, plt, save, spectrogram

sys.path.insert(0, str(ROOT / "labs"))
from utils import ALPHA_STATIONS, RECEIVING_SITES, distance_map  # noqa: E402

RECORDING = ROOT / "labs" / "media" / "lab05" / "alpha_20110202.wav"

F0 = 1e6 / 1344  # Hz; every Alpha frequency is derived from it
FREQUENCIES = {
    "F1": 16 * F0,
    "F2": 17 * F0,
    "F3": 20 * F0,
    "F4": 260 / 16 * F0,
    "F5": 259 / 16 * F0,
}
EPOCH = 3.6  # s: six segments of 0.6 s, each a 0.4 s pulse and 0.2 s pause
SEGMENT = EPOCH / 6
PULSE = 0.4

# Who transmits what in each segment (new sequence, Jacobsen 2000)
SEQUENCE = {
    "Novosibirsk": ("F1", "F2", "F3", "F3p", None, None),
    "Krasnodar": ("F3", None, "F1", "F2", None, None),
    "Khabarovsk": (None, "F3", "F2", "F1", None, None),
    "Revda": ("F2", "F4", None, "F3p", "F1", "F3"),
    "Seyda": (None, "F1", "F5", "F3p", "F3", "F2"),
}

TEXT = {
    "en": {
        "time": "Time (s)",
        "epoch_time": "Time inside the 3.6 s cycle (s)",
        "frequency": "Frequency (kHz)",
        "level": "Level above noise (dB)",
        "power": "Spectral density (dB)",
        "segment": "segment",
        "recorded": "Recorded on 2 February 2011, Serra do Montemuro, Portugal",
        "average": "Average of {n} cycles of 3.6 s",
        "lines": "Lines of equal difference of distance, Novosibirsk minus Krasnodar",
        "ours": "our line of position",
        "other": "Novosibirsk minus Khabarovsk, if Khabarovsk were heard",
        "receiver": "receiver",
    },
    "pt": {
        "time": "Tempo (s)",
        "epoch_time": "Tempo dentro do ciclo de 3,6 s (s)",
        "frequency": "Frequência (kHz)",
        "level": "Nível acima do ruído (dB)",
        "power": "Densidade espetral (dB)",
        "segment": "segmento",
        "recorded": "Gravado a 2 de fevereiro de 2011, Serra do Montemuro, Portugal",
        "average": "Média de {n} ciclos de 3,6 s",
        "lines": "Linhas de igual diferença de distâncias, Novosibirsk menos Krasnodar",
        "ours": "a nossa linha de posição",
        "other": "Novosibirsk menos Khabarovsk, se ouvíssemos Khabarovsk",
        "receiver": "recetor",
    },
}

FMIN, FMAX = 11600, 15200


def fold(power, step):
    """Average of the spectrogram over consecutive 3.6 s cycles."""
    columns = EPOCH / step
    cycles = int(power.shape[1] / columns) - 1
    width = int(columns)
    stack = [power[:, round(k * columns) : round(k * columns) + width] for k in range(cycles)]
    return np.mean(stack, axis=0), cycles


def cycle_start(folded, freqs, step):
    """Time in the cycle where segment 1 starts.

    Pulses are seen in four consecutive segments and none in the other two; the
    start is where that pattern fits best.
    """
    rows = [np.argmin(abs(freqs - FREQUENCIES[name] / 1000)) for name in ("F1", "F2", "F3")]
    energy = folded[rows].max(axis=0)
    energy = energy - np.median(energy)
    width = folded.shape[1]
    expected = np.zeros(width)
    for segment in range(4):
        begin = round(segment * SEGMENT / step)
        expected[begin : begin + round(PULSE / step)] = 1
    scores = [np.dot(np.roll(expected, shift), energy) for shift in range(width)]
    return int(np.argmax(scores)) * step


def analyse():
    signal, fs = sf.read(RECORDING)
    times, freqs, power = spectrogram(signal, fs, 0.05, 0.75, FMIN, FMAX)
    step = times[1] - times[0]
    folded, cycles = fold(power, step)
    start = cycle_start(folded, freqs, step)
    folded = np.roll(folded, -round(start / step), axis=1)
    noise = np.median(folded, axis=1, keepdims=True)
    return times, freqs, power, folded - noise, cycles, start, step


def label_frequencies(ax, names=("F1", "F2", "F3")):
    for name in names:
        ax.axhline(FREQUENCIES[name] / 1000, color=RED, linewidth=0.4, linestyle=":")
        ax.text(
            1.005,
            FREQUENCIES[name] / 1000,
            name,
            transform=ax.get_yaxis_transform(),
            va="center",
            color=RED,
        )


def pulses(start, lang):
    """Two cycles of the raw spectrogram, as in Jacobsen's first figure.

    A 0.1 s window gives 10 Hz resolution: the narrow carriers stand out from the
    lightning crashes, which spread over every frequency.
    """
    t = TEXT[lang]
    signal, fs = sf.read(RECORDING)
    times, freqs, power = spectrogram(signal, fs, 0.1, 0.9, FMIN, FMAX)
    first = start + 2 * EPOCH
    select = (times >= first) & (times < first + 2 * EPOCH)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(
        power[:, select],
        cmap=TIME_SIGNAL_CMAP,
        extent=(0, 2 * EPOCH, freqs[0], freqs[-1]),
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmin=np.percentile(power, 50),
        vmax=np.percentile(power, 99.5),
    )
    label_frequencies(ax)
    ax.set_xlabel(t["time"])
    ax.set_ylabel(t["frequency"])
    ax.set_title(t["recorded"])
    save(fig, "alpha_pulses", lang, folder="alpha")


def epoch(freqs, folded, cycles, step, lang):
    """Average cycle: what each segment carries."""
    t = TEXT[lang]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[2, 1])
    top.imshow(
        folded,
        cmap=TIME_SIGNAL_CMAP,
        extent=(0, EPOCH, freqs[0], freqs[-1]),
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmin=0,
        vmax=8,
    )
    label_frequencies(top)
    top.set_ylabel(t["frequency"])
    top.set_title(t["average"].format(n=cycles), pad=22)
    time = np.arange(folded.shape[1]) * step
    for name, color in (("F1", NAVY), ("F2", RED), ("F3", "black")):
        row = np.argmin(abs(freqs - FREQUENCIES[name] / 1000))
        bottom.plot(time, folded[row], color=color, label=name, linewidth=1.2)
    for ax in (top, bottom):
        for segment in range(1, 6):
            ax.axvline(segment * SEGMENT, color="grey", linewidth=0.6)
    for segment in range(6):
        top.text(
            (segment + 0.33) * SEGMENT,
            FMAX / 1000 + 0.08,
            f"{t['segment']} {segment + 1}",
            ha="center",
            fontsize=9,
        )
    bottom.legend(loc="upper right")
    bottom.set_ylabel(t["level"])
    bottom.set_xlabel(t["epoch_time"])
    bottom.set_xlim(0, EPOCH)
    save(fig, "alpha_epoch", lang, folder="alpha")


def band(lang):
    """Average spectrum: which Alpha frequencies are present."""
    t = TEXT[lang]
    signal, fs = sf.read(RECORDING)
    size = fs  # 1 Hz resolution
    window = np.hanning(size)
    freqs = np.fft.rfftfreq(size, 1 / fs)
    keep = (freqs > FMIN) & (freqs < FMAX)
    blocks = [signal[i : i + size] for i in range(0, len(signal) - size + 1, size)]
    power = np.mean([np.abs(np.fft.rfft(window * b))[keep] ** 2 for b in blocks], axis=0)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(freqs[keep] / 1000, 10 * np.log10(power), color=NAVY, linewidth=0.6)
    for name, value in FREQUENCIES.items():
        ax.axvline(value / 1000, color=RED, linewidth=0.5, linestyle=":")
        shift = {"F4": 0.03, "F5": -0.03}.get(name, 0)
        ax.text(
            value / 1000 + shift,
            1.01,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            color=RED,
        )
    ax.set_xlabel(t["frequency"])
    ax.set_ylabel(t["power"])
    ax.set_xlim(FMIN / 1000, FMAX / 1000)
    save(fig, "alpha_band", lang, folder="alpha")


def lines_of_position(lang):
    """Hyperbolic lines of position for the two stations heard, and one more pair."""
    text = TEXT[lang]
    receiver = RECEIVING_SITES["São Cristóvão"]
    lon, lat = np.meshgrid(np.linspace(-20, 145, 900), np.linspace(20, 75, 400))
    dist = {name: distance_map(place, lat, lon) for name, place in ALPHA_STATIONS.items()}
    here = {
        name: distance_map(place, *map(np.array, receiver))
        for name, place in ALPHA_STATIONS.items()
    }
    fig = plt.figure(figsize=(12, 6))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([-20, 145, 20, 75], ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale("110m"), edgecolor="0.5", linewidth=0.5)
    difference = dist["Novosibirsk"] - dist["Krasnodar"]
    ax.contour(
        lon,
        lat,
        difference,
        levels=np.arange(-8000, 8001, 500),
        colors="0.75",
        linewidths=0.6,
        linestyles="solid",
    )
    ours = here["Novosibirsk"] - here["Krasnodar"]
    ax.contour(lon, lat, difference, levels=[ours], colors=RED, linewidths=2.2)
    other = here["Novosibirsk"] - here["Khabarovsk"]
    ax.contour(
        lon,
        lat,
        dist["Novosibirsk"] - dist["Khabarovsk"],
        levels=[other],
        colors=NAVY,
        linewidths=1.6,
        linestyles="--",
    )
    ax.plot([], [], color=RED, linewidth=2.2, label=text["ours"])
    ax.plot([], [], color=NAVY, linewidth=1.6, linestyle="--", label=text["other"])
    for name in ("Novosibirsk", "Krasnodar", "Khabarovsk"):
        plat, plon = ALPHA_STATIONS[name]
        ax.plot(plon, plat, "^", color=NAVY, markersize=9)
        ax.text(plon + 1.5, plat + 1, name, fontsize=11)
    ax.plot(receiver[1], receiver[0], "o", color=RED, markersize=8)
    ax.text(receiver[1] + 1.5, receiver[0] - 3, text["receiver"], fontsize=11)
    ax.gridlines(draw_labels=["left", "bottom"], color="black", linewidth=0.2, linestyle=":")
    ax.legend(loc="lower right")
    ax.set_title(text["lines"])
    save(fig, "alpha_lines", lang, folder="alpha")


if __name__ == "__main__":
    times, freqs, power, folded, cycles, start, step = analyse()
    print(f"{cycles} cycles, segment 1 starts {start:.2f} s into each cycle")
    for language in LANGUAGES:
        band(language)
        pulses(start, language)
        epoch(freqs, folded, cycles, step, language)
        lines_of_position(language)
