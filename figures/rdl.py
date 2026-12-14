"""RDL Morse code sent by frequency shift keying (FSK), 21.1 kHz, 30 June 2011.

Builds the figures in wiki/assets/rdl/ from labs/media/lab03/rdl_20110630.wav.
The excerpt is cut from the original recording with:

    uv run python figures/rdl.py --excerpt <path to RDL.wav>

The palette is the one of the original 2015 RDL figures (RDLMorseplot_overlap*.py).
"""

import argparse
import sys

import numpy as np
import soundfile as sf
from matplotlib.colors import LinearSegmentedColormap
from style import LANGUAGES, NAVY, RED, ROOT, plt, save, spectrogram

sys.path.insert(0, str(ROOT / "labs"))
from utils import carrier_envelope, decode_morse, fsk_marks  # noqa: E402

RECORDING = ROOT / "labs" / "media" / "lab03" / "rdl_20110630.wav"
EXCERPT = (118.0, 178.0)  # seconds of the original RDL.wav: one full message
FOLDER = "rdl"


def _channel(dark, end_below, end_above):
    return (
        (0.0, 1.0, 1.0),
        (0.75, 1.0, 1.0),
        (0.8, 0.95, 0.95),
        (0.9, dark, dark),
        (1.0, end_below, end_above),
    )


# Palette of the original RDL figures: white, navy, dark red
RDL_CMAP = LinearSegmentedColormap(
    "vlf_rdl",
    {
        "red": _channel(0.098039, 0.6, 0.0),
        "green": _channel(0.098039, 0.0, 0.0),
        "blue": _channel(0.439216, 0.0, 1.0),
    },
    256,
)

TEXT = {
    "en": {
        "time": "Time (s)",
        "frequency": "Frequency (kHz)",
        "level": "Level (dB)",
        "recorded": "RDL, 30 June 2011, Serra do Montemuro, Portugal",
        "mark": "mark (key down)",
        "space": "space (key up)",
        "shift": "shift {s:.0f} Hz",
        "fta": "FTA, France",
        "key": "Morse key",
        "ook": "On-off keying (SAQ): the carrier stops",
        "fsk": "Frequency shift keying (RDL): the frequency changes",
        "spec": "In a spectrogram: two lines that take turns",
        "down": "down",
        "up": "up",
        "amplitude": "amplitude",
        "envelopes": "Amplitude of each frequency",
        "keyed": "Stronger frequency",
    },
    "pt": {
        "time": "Tempo (s)",
        "frequency": "Frequência (kHz)",
        "level": "Nível (dB)",
        "recorded": "RDL, 30 de junho de 2011, Serra do Montemuro, Portugal",
        "mark": "marca (tecla em baixo)",
        "space": "espaço (tecla em cima)",
        "shift": "desvio de {s:.0f} Hz",
        "fta": "FTA, França",
        "key": "Tecla de Morse",
        "ook": "Liga-desliga (SAQ): a portadora pára",
        "fsk": "Desvio de frequência (RDL): a frequência muda",
        "spec": "Num espetrograma: duas linhas que se alternam",
        "down": "baixo",
        "up": "cima",
        "amplitude": "amplitude",
        "envelopes": "Amplitude de cada frequência",
        "keyed": "Frequência mais forte",
    },
}


def cut_excerpt(original):
    signal, fs = sf.read(original)
    start, end = (int(t * fs) for t in EXCERPT)
    RECORDING.parent.mkdir(parents=True, exist_ok=True)
    sf.write(RECORDING, signal[start:end], fs, subtype="PCM_16")
    print(RECORDING.relative_to(ROOT))


def tones(signal, fs):
    """The space and mark frequencies: the strongest lines below and above 21.1 kHz."""
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
    freqs = np.fft.rfftfreq(len(signal), 1 / fs)
    found = []
    for low, high in ((21000, 21100), (21100, 21200)):
        band = (freqs > low) & (freqs < high)
        found.append(float(freqs[band][np.argmax(spectrum[band])]))
    return found  # space, mark


def keying_diagram(lang):
    """Schematic: the same Morse letters sent by on-off keying and by FSK."""
    text = TEXT[lang]
    unit = 1.0
    # R D L = .-. -.. .-..  with one unit inside letters and three between letters
    pattern = [(".-.", "R"), ("-..", "D"), (".-..", "L")]
    key, t, labels = [], 0.0, []
    for signs, letter in pattern:
        begin = t
        for k, sign in enumerate(signs):
            length = unit if sign == "." else 3 * unit
            key.append((t, t + length))
            t += length + (unit if k < len(signs) - 1 else 0)
        labels.append(((begin + t) / 2, letter))
        t += 3 * unit
    total = t
    time = np.linspace(0, total, 6000)
    down = np.zeros_like(time, dtype=bool)
    for a, b in key:
        down |= (time >= a) & (time < b)

    fig, axes = plt.subplots(4, 1, figsize=(10, 7.5), sharex=True)
    axes[0].fill_between(time, 0, down.astype(float), step="pre", color=NAVY)
    axes[0].set_yticks([0, 1], [text["up"], text["down"]])
    axes[0].set_title(text["key"], loc="left")
    for x, letter in labels:
        axes[0].text(x, 1.15, letter, ha="center", fontsize=14, color=RED)
    axes[0].set_ylim(-0.1, 1.5)

    # carrier drawn at a low, visible frequency: 4 cycles per unit
    axes[1].plot(time, down * np.sin(2 * np.pi * 4 * time), color=NAVY, linewidth=0.8)
    axes[1].set_title(text["ook"], loc="left")

    # FSK: the phase keeps going, only the frequency changes (6 and 3 cycles per unit)
    freq = np.where(down, 6.0, 3.0)
    phase = 2 * np.pi * np.cumsum(freq) * (time[1] - time[0])
    axes[2].plot(time, np.sin(phase), color=NAVY, linewidth=0.8)
    axes[2].set_title(text["fsk"], loc="left")

    axes[3].plot(time, np.where(down, 1.0, np.nan), color=RED, linewidth=4, label=text["mark"])
    axes[3].plot(time, np.where(down, np.nan, 0.0), color=NAVY, linewidth=4, label=text["space"])
    axes[3].set_ylim(-0.6, 1.6)
    axes[3].set_yticks([0, 1], ["f₁", "f₂"])
    axes[3].set_title(text["spec"], loc="left")
    axes[3].legend(loc="upper right", ncol=2, fontsize=9)
    axes[3].set_xticks([])
    for ax in axes[1:3]:
        ax.set_yticks([])
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, "rdl_keying", lang, suffix="svg", folder=FOLDER)


def tones_figure(signal, fs, space, mark, lang):
    text = TEXT[lang]
    window = signal * np.hanning(len(signal))
    spectrum = 20 * np.log10(np.abs(np.fft.rfft(window)) / len(signal) + 1e-12)
    freqs = np.fft.rfftfreq(len(signal), 1 / fs)
    # 1 Hz bins are too fine to read: average over 4 Hz
    band = (freqs > 20800) & (freqs < 21300)
    f, s = freqs[band], spectrum[band]
    n = 4 * int(round(1 / (freqs[1] - freqs[0])))
    f = f[: len(f) // n * n].reshape(-1, n).mean(axis=1)
    s = 10 * np.log10((10 ** (s[: len(s) // n * n] / 10)).reshape(-1, n).mean(axis=1))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(f / 1000, s, color=NAVY, linewidth=1)
    top = s.max()
    for freq, label, colour, side in (
        (space, text["space"], NAVY, "right"),
        (mark, text["mark"], RED, "left"),
    ):
        ax.axvline(freq / 1000, color=colour, linestyle="--", linewidth=1)
        nudge = -0.004 if side == "right" else 0.004
        ax.text(
            freq / 1000 + nudge,
            top + 2,
            f"{label}\n{freq:.0f} Hz",
            ha=side,
            va="bottom",
            color=colour,
        )
    ax.annotate(
        "",
        xy=(mark / 1000, top - 6),
        xytext=(space / 1000, top - 6),
        arrowprops={"arrowstyle": "<->", "color": "black"},
    )
    ax.text(
        (space + mark) / 2000, top - 7, text["shift"].format(s=mark - space), ha="center", va="top"
    )
    ax.text(
        20.9, s[np.argmin(abs(f - 20900))] + 2, text["fta"], ha="center", va="bottom", color="0.4"
    )
    ax.set_ylim(s.min() - 2, top + 12)
    ax.set_xlabel(text["frequency"])
    ax.set_ylabel(text["level"])
    ax.set_title(text["recorded"])
    save(fig, "rdl_tones", lang, folder=FOLDER)


def message_figure(signal, fs, lang, start=2.5, row=11.0, rows=4):
    """Like the original RDLMORSE_v4 figure: the message in rows of equal length."""
    text = TEXT[lang]
    times, freqs, power = spectrogram(
        signal, fs, window_s=0.0464, overlap=0.9, fmin=20950, fmax=21250
    )
    fig, axes = plt.subplots(rows, 1, figsize=(12, 8))
    for k, ax in enumerate(axes):
        a, b = start + k * row, start + (k + 1) * row
        sel = (times >= a) & (times <= b)
        ax.imshow(
            power[:, sel],
            cmap=RDL_CMAP,
            extent=(a, b, freqs[0], freqs[-1]),
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            vmin=np.percentile(power, 5),
            vmax=power.max(),
        )
        ax.set_yticks([21000, 21100, 21200], ["21.0", "21.1", "21.2"])
    axes[-1].set_xlabel(text["time"])
    fig.supylabel(text["frequency"])
    axes[0].set_title(text["recorded"])
    fig.tight_layout()
    save(fig, "rdl_message", lang, folder=FOLDER)


def decoding_figure(signal, fs, space, mark, lang, a=10.0, b=15.5):
    """From two amplitudes to dots and dashes: the words RDL RDL."""
    text = TEXT[lang]
    rate = 1000
    up = carrier_envelope(signal, fs, mark, 20.0, rate)
    down = carrier_envelope(signal, fs, space, 20.0, rate)
    keyed = up > down
    t = np.arange(len(up)) / rate
    sel = (t >= a) & (t <= b)
    # relative amplitude: the loudest moment of either tone in the window is 1
    scale = max(up[sel].max(), down[sel].max())
    up, down = up / scale, down / scale
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    axes[0].plot(t[sel], up[sel], color=RED, label=f"{mark:.0f} Hz, {text['mark']}")
    axes[0].plot(t[sel], down[sel], color=NAVY, label=f"{space:.0f} Hz, {text['space']}")
    axes[0].set_ylabel(text["amplitude"])
    axes[0].set_title(text["envelopes"], loc="left")
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, fontsize=9, frameon=False)
    axes[1].fill_between(t[sel], 0, keyed[sel].astype(float), step="pre", color=NAVY)
    axes[1].set_yticks([0, 1], [text["up"], text["down"]])
    axes[1].set_title(text["keyed"], loc="left")
    axes[1].set_xlabel(text["time"])
    # letter labels from the decoder, placed over each letter
    starts = np.flatnonzero(np.diff(np.r_[0, keyed[sel].astype(int)]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[keyed[sel].astype(int), 0]) == -1)
    marks = [
        (t[sel][s], t[sel][e])
        for s, e in zip(starts, ends, strict=True)
        if t[sel][e] - t[sel][s] > 0.03
    ]
    groups, current = [], [marks[0]]
    for m in marks[1:]:
        if m[0] - current[-1][1] > 0.15:
            groups.append(current)
            current = [m]
        else:
            current.append(m)
    groups.append(current)
    for group, letter in zip(groups, "RDLRDL", strict=False):
        axes[1].text(
            (group[0][0] + group[-1][1]) / 2, 1.1, letter, ha="center", color=RED, fontsize=13
        )
    axes[1].set_ylim(-0.1, 1.45)
    fig.tight_layout()
    save(fig, "rdl_decoding", lang, folder=FOLDER)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--excerpt", help="original RDL.wav: cut the excerpt again")
    args = parser.parse_args()
    if args.excerpt:
        cut_excerpt(args.excerpt)
    signal, fs = sf.read(RECORDING)
    space, mark = tones(signal, fs)
    print(f"space {space:.1f} Hz, mark {mark:.1f} Hz, shift {mark - space:.1f} Hz")
    print("decoded:", decode_morse(fsk_marks(signal, fs, mark, space)))
    for lang in LANGUAGES:
        keying_diagram(lang)
        tones_figure(signal, fs, space, mark, lang)
        message_figure(signal, fs, lang)
        decoding_figure(signal, fs, space, mark, lang)


if __name__ == "__main__":
    main()
