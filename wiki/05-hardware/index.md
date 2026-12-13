---
type: Bundle
title: VLF Receiver Hardware
description: Antennas, preamplifiers, soundcard SDR, and calibration
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T14:00:00Z"
status: draft
tags: [loop-antenna, e-field, preamplifier, soundcard, sdr, calibration]
sources:
  - id: arrl-antenna-book
    resource: https://www.arrl.org/antenna-book
    title: The ARRL Antenna Book
    author: ARRL
    last_modified: "2023-01-01"
    classification: source:official-publication
  - id: sdrplay-docs
    resource: https://www.sdrplay.com/docs/
    title: SDRplay Documentation
    author: SDRplay Ltd.
    last_modified: "2026-11-01"
    classification: source:commercial
  - id: vlf-it-hardware
    resource: http://vlf.it/hardware.html
    title: VLF.it Hardware Projects
    author: vlf.it community
    last_modified: "2026-11-15"
    classification: source:community
  - id: naturalradiolab-hardware
    resource: https://naturalradiolab.com/hardware/
    title: Natural Radio Lab Hardware
    author: naturalradiolab.com community
    last_modified: "2026-11-20"
    classification: source:community
  - id: ieee-antenna-standards
    resource: https://standards.ieee.org/
    title: IEEE Antenna Standards
    author: IEEE
    last_modified: "2024-01-01"
    classification: source:official
---

# 05-hardware — VLF Receiver Hardware

Practical receiver designs, antennas, preamplifiers, and soundcard-based SDR for VLF.

## Concepts

| Concept | Type | Status | Description |
|---------|------|--------|-------------|
| `loop-antenna-theory.md` | Reference | draft | Magnetic loop, effective height, noise floor, directivity |
| `loop-antenna-build.md` | Playbook | draft | Step-by-step: wire, frame, tuning, impedance matching |
| `e-field-probe.md` | Reference | draft | Electric field probe, high impedance, noise considerations |
| `preamplifier-design.md` | Reference | draft | Low-noise JFET/FET, gain, bandwidth, power supply |
| `soundcard-sdr.md` | Tutorial | draft | Audio interface as SDR, sampling rates, anti-aliasing |
| `calibration-procedure.md` | Playbook | draft | Antenna factor, system gain, absolute field strength |
| `interference-mitigation.md` | Playbook | draft | Powerline notch, grounding, shielding, common-mode rejection |
| `portable-setup.md` | Playbook | draft | Battery power, laptop, field deployment checklist |

## Typical Specifications

| Parameter | Loop Antenna | E-Field Probe | Source |
|-----------|--------------|---------------|--------|
| Frequency range | 3–30 kHz | 1–50 kHz | [^vlf-it-hardware] |
| Effective height | 0.1–10 m | 0.01–0.1 m | [^arrl-antenna-book] |
| Noise floor | -160 dBm/Hz | -140 dBm/Hz | [^naturalradiolab-hardware] |
| Preamplifier gain | 40–60 dB | 20–40 dB | [^vlf-it-hardware] |

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)