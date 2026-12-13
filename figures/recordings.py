"""Figures made from real recordings: MSF, DCF77 and the Russian Beta system.

The audio excerpts are in ``labs/media/lab04/``.
"""

import sys

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from style import (
    LANGUAGES,
    MEDIA,
    NAVY,
    RED,
    ROOT,
    TIME_SIGNAL_CMAP,
    plt,
    save,
    show_spectrogram,
    spectrogram,
)

sys.path.insert(0, str(ROOT / "labs"))

from utils import (  # noqa: E402
    carrier_envelope,
    decode_dcf77_bitstream,
    decode_msf_bitstream,
    extract_dcf77_bits_from_envelope,
    extract_msf_bits_from_envelope,
)

TEXT = {
    "en": {
        "signal": "Signal",
        "frequency": "Frequency (kHz)",
        "time": "Time since the start of the minute (s)",
        "seconds": "Time (s)",
        "minutes": "Time (min)",
        "power": "Spectral density (dB)",
        "recorded": "Recorded on 2 February 2011, Portugal",
        "msf_result": "Decoded: {d:02d}/{mo:02d}/20{y:02d}, {h:02d}:{m:02d} UK time",
        "dcf_result": "Decoded: {d:02d}/{mo:02d}/{y}, {h:02d}:{m:02d} CET",
        "bit": "bit",
    },
    "pt": {
        "signal": "Sinal",
        "frequency": "Frequência (kHz)",
        "time": "Tempo desde o início do minuto (s)",
        "seconds": "Tempo (s)",
        "minutes": "Tempo (min)",
        "power": "Densidade espetral (dB)",
        "recorded": "Gravado a 2 de fevereiro de 2011, Portugal",
        "msf_result": "Descodificado: {d:02d}/{mo:02d}/20{y:02d}, {h:02d}:{m:02d} hora do Reino Unido",
        "dcf_result": "Descodificado: {d:02d}/{mo:02d}/{y}, {h:02d}:{m:02d} CET",
        "bit": "bit",
    },
}


def load_time_signals():
    signal, fs = sf.read(MEDIA / "timesignals_20110202.wav")
    return signal, fs


def decode(signal, fs):
    """Decode the first complete minute of both stations."""
    msf_envelope = carrier_envelope(signal, fs, 60000)
    dcf_envelope = carrier_envelope(signal, fs, 77500)
    msf_start, bit_a, bit_b = extract_msf_bits_from_envelope(msf_envelope)[0]
    dcf_start, bits = extract_dcf77_bits_from_envelope(dcf_envelope)[0]
    msf = decode_msf_bitstream(bit_a, bit_b)
    dcf = decode_dcf77_bitstream(bits)
    # Never label a figure with bits that fail their own checks
    assert msf["minute_id_ok"] and all(msf["parity"].values()), "MSF checks failed"
    assert all(dcf["parity"].values()), "DCF77 checks failed"
    return {
        "msf": (60000, msf_start, msf_envelope, [bit_a, bit_b], msf),
        "dcf77": (77500, dcf_start, dcf_envelope, [bits[:59]], dcf),
    }


def minute_figure(signal, fs, station, decoded, lang, solution):
    """One minute in two rows of 30 s: carrier on/off above the spectrogram."""
    t = TEXT[lang]
    carrier, start, envelope, rows, result = decoded[station]
    threshold = (np.percentile(envelope, 95) + np.percentile(envelope, 2)) / 2
    first = int(start * fs)
    times, freqs, power = spectrogram(
        signal[first : first + 60 * fs], fs, 0.05, 0.9, carrier - 300, carrier + 300
    )
    fig = plt.figure(figsize=(14, 7.5))
    halves = fig.add_gridspec(2, 1, hspace=0.5 if solution else 0.25)
    for half in range(2):
        grid = halves[half].subgridspec(2, 1, height_ratios=[1, 3], hspace=0.05)
        trace, image = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
        begin, end = 30 * half, 30 * half + 30
        part = envelope[int((start + begin) * 1000) : int((start + end) * 1000)]
        trace.plot(
            begin + np.arange(len(part)) / 1000,
            median_filter(part > threshold, 41),
            color=NAVY,
            lw=0.8,
        )
        trace.set_xlim(begin, end)
        trace.set_ylim(-0.05, 1.1)
        trace.set_yticks([])
        trace.set_xticks([])
        trace.set_ylabel(t["signal"])
        trace.spines[["top", "right"]].set_visible(False)
        select = (times >= begin) & (times < end)
        show_spectrogram(image, times[select], freqs, power[:, select])
        image.set_xlim(begin, end)
        image.set_ylabel(t["frequency"])
        if solution:
            for second in range(begin, end):
                if second >= len(rows[0]):
                    continue
                marker = len(rows) == 2 and second == 0
                values = ["M"] if marker else [str(row[second]) for row in rows]
                label = "\n".join([f":{second:02d}", *values])
                trace.text(second + 0.05, 1.2, label, fontsize=8, va="bottom")
            names = "A\nB" if len(rows) == 2 else t["bit"]
            trace.text(begin - 0.2, 1.2, f"\n{names}", fontsize=8, ha="right", va="bottom")
    image.set_xlabel(t["time"])
    title = t["recorded"]
    if solution:
        year, month, day, hour, minute = (int(v) for v in result["datetime"])
        key = "msf_result" if station == "msf" else "dcf_result"
        title += "\n" + t[key].format(y=year, mo=month, d=day, h=hour, m=minute)
    fig.suptitle(f"{station.upper()} {carrier / 1000:g} kHz. {title}", y=0.99 if solution else 0.95)
    save(fig, f"{station}_minute_{'solution' if solution else 'exercise'}", lang)


def overview(signal, fs, lang):
    """Spectrum and waterfall of the band that contains both stations."""
    t = TEXT[lang]
    times, freqs, power = spectrogram(signal, fs, 0.05, 0.5, 55000, 80000)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[1, 2.5], sharex=True)
    mean = power.mean(axis=1)
    top.plot(freqs, mean, color=NAVY, linewidth=1)
    top.set_ylabel(t["power"])
    for frequency, name in ((60.0, "MSF"), (77.5, "DCF77")):
        level = mean[np.argmin(np.abs(freqs - frequency))]
        top.text(frequency, level, f" {name}", color=RED, fontsize=11, va="center")
    bottom.imshow(
        power.T,
        cmap=TIME_SIGNAL_CMAP,
        extent=(freqs[0], freqs[-1], times[0], times[-1]),
        aspect="auto",
        origin="lower",
        interpolation="nearest",
    )
    bottom.set_xlabel(t["frequency"])
    bottom.set_ylabel(t["seconds"])
    top.set_title(t["recorded"])
    fig.tight_layout()
    save(fig, "band_overview", lang)


def beta_keying(name, lang):
    """Short stretch of the 25 kHz Beta transmission."""
    t = TEXT[lang]
    signal, fs = sf.read(MEDIA / f"{name}.wav")
    times, freqs, power = spectrogram(signal, fs, 0.01, 0.5, 24000, 26000)
    fig, ax = plt.subplots(figsize=(12, 4))
    show_spectrogram(ax, times, freqs, power)
    ax.set_xlim(0.15 if name.endswith("morse") else 0, times[-1])
    ax.set_xlabel(t["seconds"])
    ax.set_ylabel(t["frequency"])
    save(fig, name, lang)


def beta_schedule(lang):
    """53 minutes of Beta transmissions, from the reduced data file."""
    t = TEXT[lang]
    data = np.load(MEDIA / "beta_20170828_schedule.npz")
    freqs, minutes, power = data["freqs_khz"], data["minutes"], data["power_db"].astype(float)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(
        power,
        cmap=TIME_SIGNAL_CMAP,
        extent=(freqs[0], freqs[-1], minutes[0], minutes[-1]),
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmin=np.percentile(power, 5),
        vmax=np.percentile(power, 98.5),
    )
    ax.set_xlabel(t["frequency"])
    ax.set_ylabel(t["minutes"])
    save(fig, "beta_20170828_schedule", lang)


def make_schedule_data(recording):
    """Rebuild the reduced data from the full recording (kept outside the repository)."""
    size = 8192
    with sf.SoundFile(recording) as source:
        fs = source.samplerate
        freqs = np.fft.rfftfreq(size, 1 / fs)
        band = (freqs >= 16000) & (freqs <= 28000)
        window = np.hamming(size)
        rows = []
        for block in source.blocks(blocksize=2 * fs, dtype="float64"):
            frames = block[: len(block) // size * size].reshape(-1, size)
            if len(frames):
                power = np.mean(np.abs(np.fft.rfft(frames * window, axis=1)[:, band]) ** 2, axis=0)
                rows.append(10 * np.log10(power + 1e-20))
    np.savez_compressed(
        MEDIA / "beta_20170828_schedule.npz",
        freqs_khz=freqs[band] / 1000,
        minutes=np.arange(len(rows)) * 2 / 60,
        power_db=np.array(rows, dtype=np.float16),
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--schedule-data"]:
        make_schedule_data(sys.argv[2])
    signal, fs = load_time_signals()
    decoded = decode(signal, fs)
    for language in LANGUAGES:
        overview(signal, fs, language)
        for station in ("msf", "dcf77"):
            for solution in (False, True):
                minute_figure(signal, fs, station, decoded, language, solution)
        for name in ("beta_20170828_morse", "beta_20170828_time"):
            beta_keying(name, language)
        beta_schedule(language)
