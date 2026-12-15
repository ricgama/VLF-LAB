"""Build the leap-second recordings of 2005 and 2008 for Lab04.

Poul-Henning Kamp recorded the VLF/LF band in Slagelse, Denmark, during two leap
seconds, with a loop antenna, a low-pass filter and a rubidium time base.

2005-12-31: 12 bits at 5,000,000 samples per second, from 16:05 UTC to about
03:12 UTC, in 667 files of exactly 60 s (the README with the files says two
minutes; each file holds 300,000,000 samples). Files 474 and 475 cover 23:59:09.37
to 00:01:08.37 UTC, with the leap second 23:59:60 in the middle.

2008-12-31: 1,000,000 samples per second, in files of 300 s. File 140 starts at
23:57:03.72 UTC and holds the whole minute of the leap second; we keep
23:58:57.72 to 00:00:30.72 UTC.

Each ``.dz2`` file is bzip2-compressed. Every byte is a signed step added to a
running sum; the bytes 127 and -128 carry on into the next byte and do not end a
sample (see ``decode.c`` next to the files). Some 2008 files, such as the first
one, hold plain 8-bit samples instead; files 140 and 141 are delta-coded.

The band is low-pass filtered to 0-92 kHz and resampled to 200,000 samples per
second, enough for MSF (60 kHz), HBG (75 kHz) and DCF77 (77.5 kHz).

usage: python scripts/make_leap_second_wav.py YEAR FOLDER
YEAR is 2005 or 2008. FOLDER holds the original files for that year, copies
given by the author to VLF-LAB.
"""

import bz2
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

OUTPUT_RATE = 200_000
OUTPUT = Path(__file__).resolve().parent.parent / "labs" / "media" / "lab04"

# Low-pass filters, each followed by keeping one sample in 5
TO_1MHZ = signal.firwin(81, 100e3, fs=5e6)
TO_200KHZ = signal.firwin(401, 92e3, fs=1e6)

RECORDINGS = {
    "2005": {
        "files": ("f0000474.dz2", "f0000475.dz2"),
        "filters": (TO_1MHZ, TO_200KHZ),
        "cut": None,  # keep both files whole
        "name": "leap_second_20051231.wav",
    },
    "2008": {
        "files": ("f0000140.dz2",),
        "filters": (TO_200KHZ,),
        "cut": (114.0, 207.0),  # seconds into file 140
        "name": "leap_second_20081231.wav",
    },
}


def delta_decode(data: bytes, start: int = 0) -> tuple[np.ndarray, int]:
    """
    Decode the delta coding of the Kamp recordings.

    Parameters
    ----------
    data : bytes
        Uncompressed bytes.
    start : int, optional
        Running sum at the start of ``data``.

    Returns
    -------
    tuple of numpy.ndarray and int
        The 12-bit samples, and the running sum at the end, for the next block.
    """
    steps = np.frombuffer(data, np.int8).astype(np.int32)
    total = np.cumsum(steps) + start
    end = int(total[-1]) if len(total) else start
    return total[(steps != 127) & (steps != -128)], end


def read_samples(path: Path, block: int = 4 << 20) -> Iterator[np.ndarray]:
    """Samples of one delta-coded ``.dz2`` file, block by block."""
    decompressor = bz2.BZ2Decompressor()
    running = 0
    with path.open("rb") as file:
        while chunk := file.read(block):
            data = decompressor.decompress(chunk)
            if data:
                samples, running = delta_decode(data, running)
                yield samples.astype(np.float32)


def downsample(paths: list[Path], filters: tuple) -> np.ndarray:
    """Join the files, then low-pass filter and keep one sample in 5, once per filter."""
    states = [np.zeros(len(h) - 1) for h in filters]
    phases = [0] * len(filters)
    out = []
    for path in paths:
        for samples in read_samples(path):
            for n, h in enumerate(filters):
                filtered, states[n] = signal.lfilter(h, 1.0, samples, zi=states[n])
                kept = filtered[(-phases[n]) % 5 :: 5]
                phases[n] = (phases[n] + len(samples)) % 5
                samples = kept
            out.append(samples.astype(np.float32))
    # Delay of the filters, in output samples
    delay = round(sum((len(h) - 1) / 2 / 5 ** (len(filters) - n) for n, h in enumerate(filters)))
    return np.concatenate(out)[delay:]


def main(year: str, folder: str) -> None:
    recording = RECORDINGS[year]
    audio = downsample([Path(folder) / f for f in recording["files"]], recording["filters"])
    if recording["cut"]:
        start, stop = recording["cut"]
        audio = audio[round(start * OUTPUT_RATE) : round(stop * OUTPUT_RATE)]
    # Scale so that the loudest sample uses about half of the 16-bit range
    audio = audio * (16384 / np.abs(audio).max())
    print(f"{len(audio) / OUTPUT_RATE:.2f} s")
    pcm = np.round(audio).astype(np.int16)
    sf.write(OUTPUT / recording["name"], pcm, OUTPUT_RATE, subtype="PCM_16")
    print("wrote", OUTPUT / recording["name"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
