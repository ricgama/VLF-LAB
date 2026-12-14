---
type: Bundle
title: Signal Theory Fundamentals
description: Core signal processing concepts for VLF analysis
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
status: draft
tags: [sampling, fourier, spectrograms, nyquist, dft, fft]
sources:
  - id: shannon-1949
    resource: https://doi.org/10.1109/JRPROC.1949.232969
    title: Communication in the Presence of Noise
    author: Shannon, C.E. (Proceedings of the IRE, 37)
    last_modified: "1949-01-01"
    x-note: read in the copy at https://fab.cba.mit.edu/classes/S62.12/docs/Shannon_noise.pdf (Theorem 1)
    classification: source:official-publication
  - id: smith-1997
    resource: https://www.dspguide.com/ch9/1.htm
    title: The Scientist and Engineer's Guide to Digital Signal Processing, chapter 9.1 (Spectral Analysis of Signals)
    author: Smith, S.W.
    last_modified: "1997-01-01"
    classification: source:official-publication
---

# 01-fundamentals — Signal Theory Fundamentals

Core mathematical foundations for VLF signal analysis.

## Pages

No page has been written in this section yet. Planned topics, in the order of Lab 1:

- Sampling and aliasing
- Fourier analysis as "multiply by a test sine and add"
- Spectrograms and the time-frequency trade-off
- Window functions
- Signal-to-noise ratio and decibels

## Key Constants

| Symbol | Value | Unit | Source |
|--------|-------|------|--------|
| $f_{\text{Nyquist}}$ | $f_s / 2$ | Hz | [^shannon-1949] |
| $\Delta f$ | $f_s / N$ | Hz/bin | [^smith-1997] |

Shannon's Theorem 1: a signal with no frequencies above $W$ is fixed by samples taken every
$1/2W$ seconds, so a sampling rate $f_s$ can hold frequencies up to $f_s/2$ [^shannon-1949].
An $N$-point DFT gives $N/2 + 1$ frequencies equally spaced from zero to $f_s/2$, so they are
$f_s/N$ apart [^smith-1997].

[^shannon-1949]: C. E. Shannon, "Communication in the Presence of Noise", Proceedings of the IRE 37 (1949), https://doi.org/10.1109/JRPROC.1949.232969
[^smith-1997]: S. W. Smith, The Scientist and Engineer's Guide to Digital Signal Processing, chapter 9.1, https://www.dspguide.com/ch9/1.htm

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)