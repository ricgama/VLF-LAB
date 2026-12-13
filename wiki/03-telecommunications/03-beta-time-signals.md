---
type: Reference
title: Russian Beta VLF Time Signal System
description: "Technical specification of the Russian Beta (RJH) VLF time signal stations: frequencies, transmission sequences, time code format, station locations, and reception analysis"
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T23:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T23:00:00Z"
status: draft
tags: [beta, rjh, time-signals, vlf, russia, morse, fsk, 40hz-modulation]
sources:
  - id: vlf-it-beta
    resource: http://www.vlf.it/russianvlf/russianvlf.htm
    title: The Russian VLF time-signal stations, "Beta"
    author: Trond Jacobsen, ALFLAB
    last_modified: "2001-12-29"
    classification: source:community
  - id: wikipedia-beta
    resource: https://en.wikipedia.org/wiki/Beta_(time_signal)
    title: Beta (time signal)
    author: Wikipedia contributors
    last_modified: "2024-11-15"
    classification: source:community
  - id: air-radiorama-beta
    resource: https://air-radiorama.blogspot.com/2017/07/checking-russian-beta-vlf-frequency-and.html
    title: Checking Russian Beta VLF frequency and time signals
    author: air-radiorama.blogspot.com
    last_modified: "2017-07-01"
    classification: source:community
  - id: imvpfri
    resource: https://www.vniiiftri.ru/
    title: Institute of Metrology for Time and Space (IMVP), VNIIFTRI
    author: VNIIFTRI
    last_modified: "2026-01-01"
    classification: source:official
  - id: wun-club
    resource: https://www.wunclub.com/
    title: Worldwide Utility News Club
    author: WUN Club
    last_modified: "2026-01-01"
    classification: source:community
---

# Russian Beta VLF Time Signal System

The **Beta** system is the Russian VLF time signal service operated by the **Institute of Metrology for Time and Space (IMVP / VNIIFTRI)** in Mendeleevo, Moscow region. It comprises six transmitters across Russia, Belarus, and Kyrgyzstan, transmitting on five VLF frequencies with a complex seasonal schedule.

## Station Network

| Station | Former ID | Location | Coordinates | Status |
|---------|-----------|----------|-------------|--------|
| **RJH63** | — | Krasnodar, Russia | 44°36'N 39°34'E | Active |
| **RJH66** | USB2 | Bishkek, Kyrgyzstan | 43°04'N 73°39'E | Active |
| **RJH69** | UNW3 | Molodechno, Belarus | 54°26'N 26°48'E | Active |
| **RJH77** | UPD8 | Arkhangelsk, Russia | 64°24'N 41°32'E | Active |
| **RJH99** | UTR3 | Nizhny Novgorod, Russia | 56°11'N 43°58'E | Active |
| **RAB99** | UQC3 | Khabarovsk, Russia | 48°30'N 134°52'E | Active (weak in EU) |

*Source: [^vlf-it-beta]*

## Frequencies

Beta operates on **5 VLF frequencies** (kHz):
- **25.00** — Primary frequency, 40 Hz modulation + time code
- **25.10** — Secondary, 5 min pure carrier after phase adjust
- **25.50** — Tertiary, 5 min pure carrier after phase adjust
- **23.00** — Short carrier segment
- **20.50** — Lowest frequency, includes FSK segment (RJH63 only)

*Only 20.50 kHz is typically receivable with soundcard receivers [^vlf-it-beta].*

## Transmission Sequences

### Sequence A: RJH66, RJH69, RJH77, RJH99, RAB99 (47 minutes)

| Time (min) | Frequency | Emission | Remarks |
|------------|-----------|----------|---------|
| XX:53–55 | — | Tune up | Phase adjustment |
| 00–01 | 25.00 | Tune up | Adjust phase |
| 01–06 | 25.00 | A0 | Carrier only |
| 06–07 | 25.00 | A1 | **Callsign ID in Morse** |
| 07–10 | 25.00 | A0 | Carrier only |
| 10–13 | 25.00 | A9 | **40 Hz modulation, DSB-FC** |
| 13–22 | 25.00 | A9 | **10 pps time code** (0.1s, 1s, 10s, 60s markers) |
| 22–25 | 25.00 | A9 | 40 Hz modulation, DSB-FC |
| 25–26 | 25.10 | Tune up | Adjust phase |
| 26–30 | 25.10 | A0 | Carrier only |
| 30–31 | 25.50 | Tune up | Adjust phase |
| 31–35 | 25.50 | A0 | Carrier only |
| 35–36 | 23.00 | Tune up | Adjust phase |
| 36–41 | 23.00 | A0 | Carrier only |
| 41–42 | 20.50 | Tune up | Adjust phase |
| 42–47 | 20.50 | A0 | Carrier only |

*XX = transmission start hour. Source: [^vlf-it-beta]*

### Sequence B: RJH63 Krasnodar (40 minutes, unique FSK ending)

| Time (min) | Frequency | Emission | Remarks |
|------------|-----------|----------|---------|
| 11:00 | 25.00 | Tune up | Adjust phase |
| 01–06 | 25.00 | A0 | Carrier only |
| 06–07 | 25.00 | A1 | **Callsign ID in Morse** |
| 07–09 | 25.00 | A0 | Carrier only |
| 09–11 | 25.00 | A9 | **40 Hz modulation, DSB-FC** |
| 11–20 | 25.00 | A9 | **10 pps time code** |
| 20–22 | 25.10 | Tune up | Adjust phase |
| 22–23 | 25.10 | A0 | Carrier only |
| 23–24 | 25.50 | Tune up | Adjust phase |
| 24–26 | 25.50 | A0 | Carrier only |
| 26–27 | 23.00 | Tune up | Adjust phase |
| 27–31 | 23.00 | A0 | Carrier only |
| 31–32 | 20.50 | Tune up | Adjust phase |
| 32–36 | 20.50 | A0 | Carrier only |
| **36–40** | **20.50** | **F1B** | **FSK 300 Hz shift (unique to RJH63)** |

*Source: [^vlf-it-beta]*

## Time Code Format (10 pps)

The time code is transmitted during the A9 emission at 25.00 kHz:

| Marker | Duration | Interval | Description |
|--------|----------|----------|-------------|
| **0.1 s** | 0.1 s | Every 0.1 s | Fast pulse train |
| **1 s** | 0.1 s | Every 1 s | Longer pulse |
| **10 s** | 1 s | Every 10 s | 1-second pulse |
| **60 s (minute)** | 10 s | Every minute | Long pulse |

The 0.1 s markers create visible overtones in spectrograms [^vlf-it-beta].

*Image reference: [^vlf-it-beta] shows long-exposure of RJH77 pulses and detail of 0.1s markers filling gaps.*

## Morse Callsign Transmission

- **When**: 6–7 minutes past the hour (minute 06–07 of sequence)
- **Speed**: Slow enough for aural reception
- **Pattern**: Repeated continuously during the 1-minute slot
- **Example**: `RJH69`, `RJH77`, etc.

Notable anomaly: RJH77 once transmitted with program out of sync — ID started with last dash of `J` (`-xxH77`) [^vlf-it-beta].

## Reception in Europe

| Station | Distance from Portugal | Best Reception | Notes |
|---------|------------------------|----------------|-------|
| RJH69 (Molodechno) | ~3,000 km | Strongest in W.Europe | Most consistent |
| RJH77 (Arkhangelsk) | ~3,500 km | Good | High latitude path |
| RJH99 (Nizhny Novgorod) | ~4,000 km | Moderate | |
| RJH63 (Krasnodar) | ~4,200 km | Weak | Only 20.5 kHz receivable |
| RJH66 (Bishkek) | ~6,500 km | Very weak | Rarely heard in EU |
| RAB99 (Khabarovsk) | ~9,000 km | Not receivable EU | Schedule tentative |

*Distances calculated from Arada observatory (40.88°N, -8.11°W) using spherical Earth model. Source: [^vlf-it-beta], own calculations.*

## Spectrogram Signatures

Key visual features in waterfall displays:

1. **40 Hz modulation** — Two sidebands at ±40 Hz around carrier, full carrier present (DSB-FC)
2. **Morse ID** — Distinct on/off keying at 25.00 kHz, ~6–7 min past hour
3. **10 pps time code** — Vertical pulse train, 0.1s markers create harmonic comb
4. **Frequency hops** — 25.00 → 25.10 → 25.50 → 23.00 → 20.50 kHz
5. **RJH63 FSK** — 300 Hz shift at 20.50 kHz, final 4 minutes (unique)

*Reference spectrograms: [^vlf-it-beta] Figures 2, 3, 4, 5, 6, 7*

## Local Recording Analysis

Recording of 28 August 2017, made in Portugal (53 minutes). The frequencies follow
each other as in sequence A above.

![53 minutes of Beta transmissions](../assets/time-signals/beta_20170828_schedule_en.png)

![RJH69 identification in Morse code at 25 kHz](../assets/time-signals/beta_20170828_morse_en.png)

![Time pulses at 25 kHz](../assets/time-signals/beta_20170828_time_en.png)

## Seasonal Schedule (Winter 2000/2001 — current as of 2001)

| Station | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---------|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| RJH63 | X | | | | | | | | | | | X | | | | | | | | | | | | | |
| RJH66 | ? | X | ? | | | | | | | | | | | | | | | | | | | | | | |
| RJH69 | X | | ? | | | | | | | | | | | | | | | | | | | | | | |
| RJH77 | ? | | | X | | | | | | | | | | | | | | | | | | | | | |
| RJH99 | X | | ? | | | | | | | | | | | | | | | | | | | | | | |
| RAB99 | ? | ? | ? | | | | | | | ? | | | | | | | | | | | | | | | |

X = verified by Klaus Betke, Trond Jacobsen et al. [^vlf-it-beta]

## Analysis Activities

### 1. Spectrogram Generation
Generate waterfall plots targeting Beta frequencies (20.5, 23.0, 25.0, 25.1, 25.5 kHz) from local recordings.

### 2. Morse ID Detection
Automated detection of callsign Morse during minute 06–07 of each sequence.

### 3. Time Code Decoding
Extract 10 pps pulse train and decode minute/second markers.

### 4. FSK Analysis (RJH63)
Demodulate 300 Hz FSK at 20.50 kHz during final 4 minutes of RJH63 sequence.

### 5. Propagation Study
Compare signal strength vs. time of day, season, solar activity using multi-year recordings.

## Related Concepts

- [03-time-signal-decoding-exercises.md](03-time-signal-decoding-exercises.md) — Hands-on exercises with real recordings
- [03-time-signal-observations.md](03-time-signal-observations.md) — Catalog of VLF recordings with metadata
- [03-msf-time-code.md](03-msf-time-code.md) — MSF 60 kHz time code
- [03-dcf77-time-code.md](03-dcf77-time-code.md) — DCF77 77.5 kHz time code

## Navigation

- **Parent**: [index.md](index.md)
- **Log**: [../log.md](../log.md)