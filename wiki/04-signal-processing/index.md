---
type: Bundle
title: Practical VLF Signal Processing
description: Applied DSP techniques for VLF analysis and detection
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T14:00:00Z"
status: draft
tags: [fft, filtering, detection, spectrograms, waterfall, python]
sources:
  - id: scipy-signal
    resource: https://docs.scipy.org/doc/scipy/reference/signal.html
    title: SciPy Signal Processing
    author: SciPy Community
    last_modified: "2026-11-01"
    classification: source:official-publication
  - id: numpy-fft
    resource: https://numpy.org/doc/stable/reference/routines.fft.html
    title: NumPy FFT Reference
    author: NumPy Community
    last_modified: "2026-11-01"
    classification: source:official-publication
  - id: vlf-lab-utils
    resource: https://github.com/vlf-lab/vlf-lab/blob/main/labs/utils.py
    title: VLF-LAB Utility Functions
    author: vlf-lab-team
    last_modified: "2026-12-12"
    classification: source:community
  - id: vlf-it-software
    resource: http://vlf.it/software.html
    title: VLF.it Software Tools
    author: vlf.it community
    last_modified: "2026-11-15"
    classification: source:community
---

# 04-signal-processing — Practical VLF Signal Processing

Applied digital signal processing techniques for VLF analysis, detection, and visualization.

## Concepts

| Concept | Type | Status | Description |
|---------|------|--------|-------------|
| `fft-best-practices.md` | Tutorial | draft | Zero-padding, windowing, averaging, dB scaling |
| `bandpass-filtering.md` | Tutorial | draft | FIR/IIR design, notch filters, powerline rejection |
| `spectrogram-generation.md` | Tutorial | draft | STFT parameters, overlap, color mapping, dynamic range |
| `waterfall-display.md` | Tutorial | draft | Real-time waterfall, persistence, gain control |
| `sid-detection-algorithm.md` | AttestedComputation | draft | Automated SID detection with thresholding |
| `noise-reduction.md` | Tutorial | draft | Spectral subtraction, Wiener filtering, median filtering |
| `feature-extraction.md` | Tutorial | draft | Peak detection, bandwidth, duration, rise/fall time |
| `calibration-procedure.md` | Playbook | draft | Absolute calibration, antenna factor, system gain |

## Key Algorithms (from `labs/utils.py`)

| Function | Purpose | Verification |
|----------|---------|--------------|
| `compute_spectrogram()` | STFT with configurable windows | Unit tested |
| `apply_bandpass()` | FIR bandpass filter | Unit tested |
| `detect_sids()` | Automated SID detection | Test vectors |
| `calibrate_spectrum()` | Absolute amplitude calibration | Reference trace |

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)