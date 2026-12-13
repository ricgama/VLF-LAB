---
type: Bundle
title: VLF-LAB Knowledge Wiki
description: Open Knowledge Format v0.3 bundle for Very Low Frequency signal analysis education and research
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T14:00:00Z"
status: draft
stale_after: "2027-06-12T00:00:00Z"
tags: [vlf, radio, education, signal-processing, steam, citizen-science]
sources:
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: OKF v0.3 Specification
    author: open-knowledge-format
    last_modified: "2026-11-18T00:00:00Z"
    usage_window: { from: "2026-11-18", to: "2026-12-31" }
---

# VLF-LAB Knowledge Wiki

Open Knowledge Format v0.3 bundle for **Very Low Frequency (VLF)** signal analysis, combining mathematics, physics, telecommunications, and STEAM education.

## Bundle Structure

| Directory | Concepts | Status |
|-----------|----------|--------|
| [01-fundamentals](01-fundamentals/index.md) | Signal theory: sampling, Fourier, spectrograms | draft |
| [02-vlf-physics](02-vlf-physics/index.md) | Propagation physics: waveguide, ionosphere, solar effects | draft |
| [03-telecommunications](03-telecommunications/index.md) | Comms systems: Morse, time signals, navigation, military | draft |
| [04-signal-processing](04-signal-processing/index.md) | Practical DSP: FFT, windows, filters, detection | draft |
| [05-hardware](05-hardware/index.md) | Receivers: loop antennas, E-field probes, soundcard SDR | draft |
| [06-education](06-education/index.md) | STEAM pedagogy: objectives, assessment, projects | draft |

## Concept Types

| Type | Description |
|------|-------------|
| `Reference` | Definitions, formulas, constants, specifications |
| `Tutorial` | Step-by-step learning content |
| `Standard` | ITU/ARRL/NASA/NOAA official standards |
| `Playbook` | Procedures: antenna build, calibration, observation |
| `AttestedComputation` | Verified algorithms with test cases |

## Trust Tiers (per OKF §5.3)

- **human-reviewed** - Verified by `human:` actor at or after `generated.at`
- **machine-confirmed** - Verified by non-human actor only
- **unverified** - No current verification event

## Source Classification

All claims must cite sources via `sources[].id` footnotes:

| Classification | Tag | Examples |
|----------------|-----|----------|
| Official institutions | `source:official` | NASA, ESA, NOAA, ITU, universities |
| Official publications | `source:official-publication` | Peer-reviewed journals, standards docs |
| Community/amateur | `source:community` | vlf.it, naturalradiolab.com, ham radio blogs |
| Commercial | `source:commercial` | Vendor documentation |

## Navigation

- **Log**: [log.md](log.md) - Chronological change history
- **Subdirectories**: Each has its own `index.md` listing concepts