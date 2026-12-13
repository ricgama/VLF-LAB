---
type: Reference
title: Russian Alpha RSDN-20 VLF Navigation System
description: "Technical specification of the Russian Alpha (RSDN-20) VLF hyperbolic navigation system: frequencies, transmission sequences, transmitter locations, signal structure, and reception analysis"
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-13T18:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-13T18:00:00Z"
status: draft
tags: [alpha, rsdn-20, navigation, vlf, hyperbolic, russia, phase-measurement]
sources:
  - id: vlf-it-alpha
    resource: http://www.vlf.it/alphatrond/alpha.htm
    title: The Russian VLF Navaid System, Alpha, RSDN-20
    author: Trond Jacobsen, ALFLAB
    last_modified: "2000-07-07"
    classification: source:community
  - id: wikipedia-alpha
    resource: https://en.wikipedia.org/wiki/Alpha_(navigation)
    title: Alpha (navigation system)
    author: Wikipedia contributors
    last_modified: "2024-11-15"
    classification: source:community
  - id: russian-alpha-ieee
    resource: https://doi.org/10.1109/LAWP.2019.2920000
    title: Russian Alpha Navigation System
    author: Various
    last_modified: "2019-06-01"
    classification: source:official-publication
---

# Russian Alpha RSDN-20 VLF Navigation System

**Alpha** (Russian: **RSDN-20** — *Радиосистема Дальней Навигации-20*) is a **hyperbolic VLF radionavigation system** operated by Russia. It is the Russian equivalent of the now-decommissioned Western **Omega** system. The system transmits a repeating 3.6-second sequence from multiple synchronized stations, enabling position fixing via phase-difference measurements.

## System Overview

| Parameter | Value |
|-----------|-------|
| **System Name** | Alpha / RSDN-20 |
| **Type** | Hyperbolic VLF navigation |
| **Epoch Duration** | 3.6 seconds (6 pulses × 400 ms + 5 gaps × 200 ms) |
| **Overall Phase Period** | 25.2 seconds (7 × 3.6 s epochs) |
| **Pulse Duration** | 400 ms |
| **Inter-pulse Gap** | 200 ms |
| **Modulation** | None (pure carrier pulses) |
| **Status** | Partially operational (as of 2000) |

*Source: [^vlf-it-alpha]*

## Transmitter Network

### Active Stations (per 2000 data)

| Station | Location | Coordinates | ID | Notes |
|---------|----------|-------------|-----|-------|
| **Novosibirsk** | Novosibirsk, Russia | 55°45'22.0"N 84°26'52.4"E | Master | Master station |
| **Krasnodar** | Krasnodar, Russia | 45°24'17.9"N 38°09'29.0"E | — | Black Sea coast |
| **Khabarovsk** | El'ban (near Khabarovsk), Russia | 50°04'23.9"N 136°36'24.1"E | — | Far East |
| **Revda** | Revda (Kola Peninsula), Russia | 68°02'07.8"N 34°41'00.0"E | — | Added ~1991 |
| **Seyda** | Seyda (near Chardzhou), Turkmenistan | 39°28'16.0"N 62°43'07.3"E | — | Added ~1991, likely inactive |

*Note: Khabarovsk is at El'ban village, NOT Komsomolsk-na-Amur. Source: [^vlf-it-alpha]*

### Historical 3-Station Configuration (pre-1991)
- Novosibirsk (Master)
- Krasnodar
- Komsomolsk-na-Amur (later replaced by Khabarovsk)

*With only 3 stations, system availability was very limited — loss of one station made navigation nearly impossible. Source: [^vlf-it-alpha]*

## Frequency Structure

### Primary Frequencies (mathematically related to F0 = 744 1/21 Hz = 1 MHz / 1344)

| Designation | Frequency | Formula | Use |
|-------------|-----------|---------|-----|
| **F0** | 744.0476... Hz | 1 MHz / 1344 | Base harmonic |
| **F1** | **11,904.76190 Hz** | 16 × F0 | Navigation |
| **F2** | **12,648.80952 Hz** | 17 × F0 | Navigation |
| **F3** | **14,880.95238 Hz** | 20 × F0 | Navigation |
| **F3p** | **14,881.09127 Hz** | F3 + 5/36 Hz | Master (Novosibirsk) unique |
| **F4** | **12,090.77381 Hz** | (260/16) × F0 | Revda exclusive |
| **F5** | **12,044.27083 Hz** | (259/16) × F0 | Seyda exclusive |

*All primary frequencies are non-integer multiples of 1/3.6 s = 0.2777... Hz. Source: [^vlf-it-alpha]*

### Secondary Frequencies (rarely used, multiples of 781.25 Hz)

| Designation | Frequency | Formula |
|-------------|-----------|---------|
| **F6** | 12,500.000 Hz | 16 × 781.25 Hz |
| **F7** | 13,281.250 Hz | 17 × 781.25 Hz |
| **F8** | 15,625.000 Hz | 20 × 781.25 Hz |
| **Fx** | 12,700.000 Hz | Unlisted, observed at Revda |

*Source: [^vlf-it-alpha]*

## Transmission Sequences

### Old Sequence (3-Station Configuration)

| Segment | 1 | 2 | 3 | 4 | 5 | 6 |
|---------|---|---|---|---|---|---|
| **F3 (14.881 kHz)** | Novosibirsk | Novosibirsk | Krasnodar | Komsomolsk | | |
| **F2 (12.649 kHz)** | | Komsomolsk | Krasnodar | Novosibirsk | | |
| **F1 (11.905 kHz)** | Krasnodar | Komsomolsk | Novosibirsk | Novosibirsk | Novosibirsk | |

*Source: [^vlf-it-alpha]*

### New Sequence (5-Station Configuration, post-1991)

#### By Frequency

| Segment | 1 | 2 | 3 | 4 | 5 | 6 |
|---------|---|---|---|---|---|---|
| **F3p (14.881091 kHz)** | Novosibirsk | Revda, Seyda | | | | |
| **F3 (14.880952 kHz)** | Krasnodar | Khabarovsk | Novosibirsk | Seyda | Revda | |
| **F2 (12.648809 kHz)** | Revda | Novosibirsk | Khabarovsk | Krasnodar | Seyda | |
| **F4 (12.090773 kHz)** | Revda | | | | | |
| **F5 (12.044270 kHz)** | | Seyda | | | | |
| **F1 (11.904761 kHz)** | Novosibirsk | Seyda | Krasnodar | Khabarovsk | Revda | |

#### By Transmitter Site

| Station | 1 | 2 | 3 | 4 | 5 | 6 |
|---------|---|---|---|---|---|---|
| **Novosibirsk** | F1 | F2 | F3 | F3p | | |
| **Krasnodar** | F3 | F1 | F2 | | | |
| **Khabarovsk** | F3 | F2 | F1 | | | |
| **Revda** | F2 | F4 | F3p | F1 | F3 | |
| **Seyda** | F1 | F5 | F3p | F3 | F2 | |

*Source: [^vlf-it-alpha]*

## Signal Structure

### Epoch Timing (3.6 seconds)

```
Segment 1: 400 ms pulse → 200 ms gap
Segment 2: 400 ms pulse → 200 ms gap
Segment 3: 400 ms pulse → 200 ms gap
Segment 4: 400 ms pulse → 200 ms gap
Segment 5: 400 ms pulse → 200 ms gap
Segment 6: 400 ms pulse → (end of epoch)
```

Total active transmission: 6 × 400 ms = 2.4 s per 3.6 s epoch (67% duty cycle)

### Phase Behavior

- Carrier phase **does not** reset each 3.6 s epoch
- Overall phase repeats every **25.2 seconds** (7 epochs)
- Sudden phase shifts daily at **2100 UTC** (0000 Moscow time):
  - F2: 360°/7 = 51.4°
  - F3: 2×360°/7 = 102.9°
  - F1: 3×360°/7 = 154.3°
- Purpose: Reset phase to zero at start of each day (non-integer cycles per 24h)

*Source: [^vlf-it-alpha]*

## Navigation Principle

### Hyperbolic Position Fixing

1. **Master station** (Novosibirsk) transmits reference phase
2. **Slave stations** transmit synchronized phases
3. Receiver measures **phase difference** between master and slave at common frequency
4. Phase difference → **hyperbolic line of position** (LOP)
5. Two slave stations → intersection of two hyperbolas → 2D position

### Measured Quantities

| Measurement | Description |
|-------------|-------------|
| **Common frequency phase** | Phase of master/slave at same frequency (e.g., both at F1) |
| **Difference frequency phase** | Phase of master at F1 minus slave at F2 (or similar) |
| **Lane identification** | Resolving 2π ambiguity using multiple frequencies |

*Source: [^vlf-it-alpha] — Early Soviet PIRS-1R receiver used mechanical commutators and phase discriminators*

## Reception in Europe

| Station | Distance from Portugal | Reception Quality | Best Frequencies |
|---------|------------------------|-------------------|------------------|
| Novosibirsk (Master) | ~6,500 km | Weak | F1, F2, F3 |
| Krasnodar | ~4,200 km | Moderate | F1, F2, F3 |
| Revda (Kola) | ~3,800 km | Good | F1, F2, F3, F3p, F4 |
| Khabarovsk | ~9,000 km | Very weak/none | — |
| Seyda | ~5,500 km | Weak/none | F1, F3, F5 |

*Distances from Avelinha observatory (40.88°N, 8.11°W). Source: [^vlf-it-alpha], own calculations*

## Spectrogram Signatures

Key visual features in waterfall displays:

1. **6-pulse pattern** — Six 400 ms pulses with 200 ms gaps, repeating every 3.6 s
2. **Frequency hopping** — Each segment on different frequency (F1/F2/F3/F3p/F4/F5)
3. **Station multiplexing** — Multiple stations on same frequency in different segments
4. **Phase continuity** — Phase evolves across 7-epoch (25.2 s) cycle
5. **Daily phase jumps** — Sudden shifts at 2100 UTC visible as discontinuities

*Reference spectrograms: [^vlf-it-alpha] Figures 1, 2, 5*

## Local Recording Analysis

VLF-LAB archive contains a recording suitable for Alpha analysis:

| Recording | Date | Duration | Sample Rate | Alpha Coverage |
|-----------|------|----------|-------------|----------------|
| `g6.wav` | 2011-02-02 | ~3.4 min | 192 kHz | 10–16 kHz (full Alpha band) |

**File**: `/media/gama/0634510C4A8ECCC0/VLF/Observações_new/g6/g6.wav` (78 MB)

Legacy analysis products (from original scripts):
- `g6.png` — Full spectrogram 10–30 kHz
- `g6nomes.png` — Annotated with station labels
- `esp1.pdf` / `espmed1.pdf` — Spectrum + waterfall (LaTeX/TikZ)

## Analysis Activities

### 1. Spectrogram Generation
Generate waterfall plots targeting 11.9–15.6 kHz band from `g6.wav`.

### 2. Pulse Pattern Detection
Identify 3.6 s epoch structure, 400 ms pulses, 200 ms gaps.

### 3. Station Identification
Match observed frequencies/segments to transmission sequence tables.

### 4. Phase Measurement
Extract carrier phase per segment for hyperbolic LOP computation.

### 5. Daily Phase Jump Detection
Monitor for 2100 UTC phase discontinuities.

## Related Concepts

- [02-vlf-physics/omega-navigation.md](../02-vlf-physics/omega-navigation.md) — Western Omega system (decommissioned 1997)
- [03-telecommunications/03-beta-time-signals.md](../03-telecommunications/03-beta-time-signals.md) — Russian Beta time signals (different system)
- [01-fundamentals/phase-measurement.md](../01-fundamentals/phase-measurement.md) — Phase difference principles
- [04-signal-processing/coherent-integration.md](../04-signal-processing/coherent-integration.md) — Long integration for weak signals

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)