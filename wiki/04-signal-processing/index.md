---
type: Bundle
title: Practical VLF Signal Processing
description: Applied DSP techniques for VLF analysis and detection
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
status: draft
tags: [fft, filtering, detection, spectrograms, waterfall, python]
sources:
  - id: numpy-rfft
    resource: https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html
    title: numpy.fft.rfft
    author: NumPy Developers
    last_modified: "2026-12-14"
    classification: source:official-publication
  - id: scipy-butter
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html
    title: scipy.signal.butter
    author: SciPy Developers
    last_modified: "2026-12-14"
    classification: source:official-publication
  - id: scipy-sosfiltfilt
    resource: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html
    title: scipy.signal.sosfiltfilt
    author: SciPy Developers
    last_modified: "2026-12-14"
    classification: source:official-publication
---

# 04-signal-processing — Practical VLF Signal Processing

Applied digital signal processing techniques for VLF analysis, detection, and visualization.

## Pages

No page has been written in this section yet. Planned topics:

- Making a spectrogram: segment length, overlap and colour scale
- Following one carrier: the envelope of a station
- Reading keyed signals: on-off keying and frequency shift keying

## Functions in `labs/utils.py`

The labs use these functions. The tests are in `tests/`; the plotting functions are checked
by running the notebooks (`scripts/check.py --execute`).

| Function | What it does | Built on | Checked by |
|----------|--------------|----------|------------|
| `compute_spectrogram()`, `plot_spectrogram()`, `plot_spectrogram_highres()` | Spectrogram from overlapping FFT segments | `numpy.fft.rfft` [^numpy-rfft] | Notebooks |
| `alias_frequency()`, `plot_sampling()` | Frequency seen after sampling; sampling figure | — | `test_places.py`, notebooks |
| `carrier_envelope()` | Amplitude of one carrier over time | `scipy.signal.butter`, `sosfiltfilt` [^scipy-butter] [^scipy-sosfiltfilt] | `test_time_codes.py` |
| `extract_msf_bits_from_envelope()`, `decode_msf_bitstream()` | MSF time code | `carrier_envelope()` | `test_time_codes.py` |
| `extract_dcf77_bits_from_envelope()`, `decode_dcf77_bitstream()` | DCF77 time code | `carrier_envelope()` | `test_time_codes.py` |
| `fsk_marks()`, `decode_morse()` | Morse sent by frequency shift keying | `carrier_envelope()` | `test_morse.py` |
| `great_circle_distance()`, `distance_map()` | Distances on the Earth | — | `test_places.py` |
| `calculate_azimuth()` | Direction from one place to another | — | Notebooks |

[^numpy-rfft]: NumPy, "numpy.fft.rfft", https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html
[^scipy-butter]: SciPy, "scipy.signal.butter", https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html
[^scipy-sosfiltfilt]: SciPy, "scipy.signal.sosfiltfilt", https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)