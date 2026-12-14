---
type: Bundle
title: Signal Theory Fundamentals
description: Core signal processing concepts for VLF analysis
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T14:00:00Z"
status: draft
tags: [sampling, fourier, spectrograms, nyquist, dft, fft]
sources:
  - id: shannon-1949
    resource: https://doi.org/10.1109/JRPROC.1949.232969
    title: Communication in the Presence of Noise
    author: Shannon, C.E. (Proceedings of the IRE, 37)
    last_modified: "1949-01-01"
    classification: source:official-publication
  - id: smith-1997
    resource: https://www.dspguide.com/
    title: The Scientist and Engineer's Guide to Digital Signal Processing
    author: Smith, S.W.
    last_modified: "1997-01-01"
    classification: source:official-publication
---

# 01-fundamentals — Signal Theory Fundamentals

Core mathematical foundations for VLF signal analysis.

## Concepts

| Concept | Type | Status | Description |
|---------|------|--------|-------------|
| `nyquist-shannon.md` | Reference | draft | Sampling theorem, aliasing, minimum sampling rate |
| `discrete-fourier-transform.md` | Reference | draft | DFT definition, properties, computational complexity |
| `fast-fourier-transform.md` | Reference | draft | FFT algorithms, Cooley-Tukey, real-valued optimization |
| `spectrogram-fundamentals.md` | Reference | draft | STFT, windowing, time-frequency resolution tradeoff |
| `window-functions.md` | Reference | draft | Hann, Hamming, Blackman, Kaiser windows, spectral leakage |
| `signal-to-noise-ratio.md` | Reference | draft | SNR definitions, dB scale, detection thresholds |
| `sampling-practical.md` | Tutorial | draft | Soundcard sampling, anti-aliasing, VLF-specific rates |
| `fft-implementation.md` | AttestedComputation | draft | Verified FFT with test vectors |

## Key Constants

| Symbol | Value | Unit | Source |
|--------|-------|------|--------|
| $f_{\text{Nyquist}}$ | $f_s / 2$ | Hz | [^shannon-1949] |
| $\Delta f$ | $f_s / N$ | Hz/bin | [^smith-1997] |

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)