---
type: Bundle
title: VLF Propagation Physics
description: Physics of VLF wave propagation in Earth-ionosphere waveguide
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T14:00:00Z"
status: draft
tags: [waveguide, ionosphere, solar-flare, sids, propagation, modes]
sources:
  - id: wait-1962
    resource: https://doi.org/10.1109/JRPROC.1962.288056
    title: Electromagnetic Waves in Stratified Media
    author: Wait, J.R.
    last_modified: "1962-01-01"
    classification: source:official-publication
  - id: budden-1985
    resource: https://doi.org/10.1017/CBO9780511564112
    title: The Propagation of Radio Waves
    author: Budden, K.G.
    last_modified: "1985-01-01"
    classification: source:official-publication
  - id: hargreaves-1992
    resource: https://doi.org/10.1016/C2013-0-10682-9
    title: The Solar-Terrestrial Environment
    author: Hargreaves, J.K.
    last_modified: "1992-01-01"
    classification: source:official-publication
  - id: noaa-space-weather
    resource: https://www.swpc.noaa.gov/
    title: Space Weather Prediction Center
    author: NOAA/SWPC
    last_modified: "2026-12-01"
    classification: source:official
  - id: vlf-it
    resource: http://vlf.it/
    title: VLF.it — Amateur VLF Observations
    author: vlf.it community
    last_modified: "2026-11-15"
    classification: source:community
---

# 02-vlf-physics — VLF Propagation Physics

Physics of Very Low Frequency wave propagation in the Earth-ionosphere waveguide.

## Concepts

| Concept | Type | Status | Description |
|---------|------|--------|-------------|
| `earth-ionosphere-waveguide.md` | Reference | draft | Waveguide boundaries, mode theory, cutoff frequencies |
| `ionospheric-layers.md` | Reference | draft | D/E/F regions, electron density, collision frequency |
| `mode-propagation.md` | Reference | draft | TM modes, attenuation, phase velocity, modal interference |
| `solar-flare-effects.md` | Reference | draft | SIDs, D-region ionization, amplitude/phase perturbations |
| `diurnal-variation.md` | Reference | draft | Day/night terminator, modal interference patterns |
| `geomagnetic-effects.md` | Reference | draft | Magnetic field influence, anisotropy, whistlers |
| `propagation-prediction.md` | Tutorial | draft | LWPC, MODES, practical prediction tools |
| `sid-detection.md` | AttestedComputation | draft | Automated SID detection algorithm with validation |

## Key Parameters

| Symbol | Typical Value | Unit | Source |
|--------|---------------|------|--------|
| $h'$ (D-region height) | 70–90 | km | [^wait-1962] |
| $\beta$ (sharpness) | 0.3–0.6 | km$^{-1}$ | [^budden-1985] |
| $f_{\text{cutoff}}$ (1st mode) | ~1.7 | kHz | [^wait-1962] |
| Solar flare SID amplitude | 1–20 | dB | [^noaa-space-weather] |

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)