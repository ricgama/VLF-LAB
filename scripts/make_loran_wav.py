"""Build the Loran-C recording for Lab05 from Poul-Henning Kamp's 2005 recording.

Kamp recorded the VLF/LF band in Slagelse, Denmark, on 31 December 2005 at 5,000,000
samples per second (see ``make_leap_second_wav.py`` for the file format). The Lab04 file
stops at 92 kHz; Loran-C used 90-110 kHz, so this file keeps 0-120 kHz, resampled to
250,000 samples per second (Nyquist frequency 125 kHz).

usage: python scripts/make_loran_wav.py FOLDER [SECONDS]
FOLDER holds f0000475.dz2, a copy given by the author to VLF-LAB. The file starts at
00:00:09.368 UTC on 1 January 2006; we keep its first SECONDS seconds (default 30).
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from make_leap_second_wav import read_samples
from scipy import signal

OUTPUT_RATE = 250_000
OUTPUT = Path(__file__).resolve().parent.parent / "labs" / "media" / "lab05"
NAME = "loran_c_20060101.wav"

# Low-pass filters, each followed by keeping one sample in `factor`
STAGES = (
    (signal.firwin(81, 150e3, fs=5e6), 5),  # 5 MHz -> 1 MHz
    (signal.firwin(401, 120e3, fs=1e6), 4),  # 1 MHz -> 250 kHz
)


def downsample(path: Path, seconds: float) -> np.ndarray:
    """Low-pass filter and decimate the first ``seconds`` of one file, stage by stage."""
    states = [np.zeros(len(h) - 1) for h, _ in STAGES]
    phases = [0] * len(STAGES)
    out, n_out = [], 0
    # Delay of the filters, in output samples
    delay = round((len(STAGES[0][0]) - 1) / 2 / 20 + (len(STAGES[1][0]) - 1) / 2 / STAGES[1][1])
    wanted = round(seconds * OUTPUT_RATE) + delay
    for samples in read_samples(path):
        for n, (h, factor) in enumerate(STAGES):
            filtered, states[n] = signal.lfilter(h, 1.0, samples, zi=states[n])
            kept = filtered[(-phases[n]) % factor :: factor]
            phases[n] = (phases[n] + len(samples)) % factor
            samples = kept
        out.append(samples.astype(np.float32))
        n_out += len(samples)
        if n_out >= wanted:
            break
    return np.concatenate(out)[delay:wanted]


def main(folder: str, seconds: float = 30.0) -> None:
    audio = downsample(Path(folder) / "f0000475.dz2", seconds)
    # Scale so that the loudest sample uses about half of the 16-bit range
    audio = audio * (16384 / np.abs(audio).max())
    print(f"{len(audio) / OUTPUT_RATE:.2f} s")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUTPUT / NAME, np.round(audio).astype(np.int16), OUTPUT_RATE, subtype="PCM_16")
    print("wrote", OUTPUT / NAME)


if __name__ == "__main__":
    main(sys.argv[1], *(float(a) for a in sys.argv[2:]))
