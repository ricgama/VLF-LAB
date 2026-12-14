---
type: Bundle
title: VLF Telecommunications Systems
description: Historical and current VLF communication systems and signals
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T14:00:00Z"
status: draft
tags: [morse, time-signals, navigation, military, submarine, itu]
sources:
  - id: itu-rr
    resource: https://www.itu.int/pub/R-REG-RR
    title: ITU Radio Regulations
    author: International Telecommunication Union
    last_modified: "2024-01-01"
    classification: source:official
  - id: arrl-handbook
    resource: https://www.arrl.org/handbook
    title: The ARRL Handbook for Radio Communications
    author: ARRL
    last_modified: "2024-01-01"
    classification: source:official-publication
  - id: nist-time
    resource: https://www.nist.gov/pml/time-and-frequency-division
    title: NIST Time and Frequency Division
    author: NIST
    last_modified: "2026-12-01"
    classification: source:official
  - id: bipm-2025
    resource: https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
    title: BIPM Annual Report on Time Activities, Time signals (2025)
    author: Bureau International des Poids et Mesures
    last_modified: "2026-03-31"
    classification: source:official
  - id: gu-2020
    resource: https://doi.org/10.1029/2020GL090165
    title: Alpha Transmitter Signal Reflection and Triggered Emissions
    author: W. Gu, L. Chen, Z. Xia, X. An, R. B. Horne (Geophysical Research Letters, 47, e2020GL090165)
    last_modified: "2020-11-01"
    classification: source:official-publication
  - id: vlf-it-alpha
    resource: http://www.vlf.it/alphatrond/alpha.htm
    title: The Russian VLF Navaid System, Alpha, RSDN-20
    author: Trond Jacobsen, ALFLAB
    last_modified: "2000-07-07"
    classification: source:community
  - id: vlf-it-beta
    resource: http://www.vlf.it/russianvlf/russianvlf.htm
    title: The Russian VLF time-signal stations, "Beta"
    author: Trond Jacobsen, ALFLAB
    last_modified: "2001-12-29"
    classification: source:community
  - id: naturalradiolab
    resource: https://naturalradiolab.com/
    title: Natural Radio Lab
    author: naturalradiolab.com community
    last_modified: "2026-11-20"
    classification: source:community
---

# 03-telecommunications — VLF Telecommunications Systems

Overview of VLF communication systems, time signals, and navigation beacons.

## Concepts

| Concept | Type | Status | Description |
|---------|------|--------|-------------|
| `morse-code-vlf.md` | Reference | planned | CW telegraphy, bandwidth, keying methods |
| `time-signal-stations.md` | Reference | planned | DCF77, MSF, WWVB, JJY, BPC — formats, schedules |
| [03-msf-time-code.md](03-msf-time-code.md) | Reference | draft | MSF 60 kHz time/date code: bit allocation, BCD, DUT1, parity |
| [03-dcf77-time-code.md](03-dcf77-time-code.md) | Reference | draft | DCF77 77.5 kHz time/date code: AM coding, BCD, zone bits, parity |
| [03-beta-time-signals.md](03-beta-time-signals.md) | Reference | draft | Russian Beta VLF time signals: BIPM stations and schedules, sequence, pulses, local recording |
| [03-rdl-fsk.md](03-rdl-fsk.md) | Reference | draft | RDL, Russian Navy Morse by frequency shift keying, with a message decoded from our recording |
| [03-alpha-rsdn20.md](03-alpha-rsdn20.md) | Reference | draft | Russian Alpha (RSDN-20) hyperbolic navigation, with our recording and figures |
| [03-time-signal-decoding-exercises.md](03-time-signal-decoding-exercises.md) | Tutorial | draft | Hands-on decoding exercises with real VLF recordings |
| [03-time-signal-observations.md](03-time-signal-observations.md) | Reference | draft | Catalog of VLF time signal recordings with metadata |
| `submarine-comms.md` | Reference | planned | NATO, US, Russian systems, ELF/VLF, modulation |
| `omega-navigation.md` | Reference | planned | Historical Omega system (decommissioned 1997) |
| `itu-allocations.md` | Standard | planned | ITU-R RR Article 5, VLF band allocations |
| `signal-identification.md` | Tutorial | planned | Waterfall recognition, baud rate, modulation ID |
| `station-database.md` | Reference | planned | Active/inactive stations, frequencies, locations |

## Major VLF Stations

| Station | Frequency | Location | Type | Source |
|---------|-----------|----------|------|--------|
| DCF77 | 77.5 kHz | Mainflingen, DE | Time signal | [^itu-rr] |
| MSF | 60.0 kHz | Anthorn, UK | Time signal | [^itu-rr] |
| WWVB | 60.0 kHz | Fort Collins, US | Time signal | [^nist-time] |
| JJY | 40.0/60.0 kHz | Japan | Time signal | [^itu-rr] |
| BPC | 68.5 kHz | Shangqiu, CN | Time signal | [^itu-rr] |
| Alpha (RSDN-20) | 11.9–14.9 kHz | Russia | Navigation | [^vlf-it-alpha] [^gu-2020] |
| RDL | 18.1/21.1 kHz | Krasnodar, RU (reported) | Navy messages, FSK Morse | [RDL page](03-rdl-fsk.md) |
| RJH-63 | 25.0/25.1/25.5/23.0/20.5 kHz | Krasnodar, RU | Time signal (Beta) | [^bipm-2025] |
| RJH-69 | 25.0/25.1/25.5/23.0/20.5 kHz | Molodechno, BY | Time signal (Beta) | [^bipm-2025] |
| RJH-77 | 25.0/25.1/25.5/23.0/20.5 kHz | Arkhangelsk, RU | Time signal (Beta) | [^bipm-2025] |
| RJH-86 | 25.0/25.1/25.5/23.0/20.5 kHz | Bishkek, KG | Time signal (Beta) | [^bipm-2025] |
| RJH-90 | 25.0/25.1/25.5/23.0/20.5 kHz | Nizhni Novgorod, RU | Time signal (Beta) | [^bipm-2025] |
| RAB-99 | 25.0/25.1/25.5/23.0/20.5 kHz | Khabarovsk, RU | Time signal (Beta) | [^bipm-2025] |

The ITU and NIST rows still cite sources that have not been checked page by page; see the
[Alpha](03-alpha-rsdn20.md) and [Beta](03-beta-time-signals.md) pages for the verified details.

[^itu-rr]: International Telecommunication Union, Radio Regulations, https://www.itu.int/pub/R-REG-RR
[^nist-time]: NIST Time and Frequency Division, https://www.nist.gov/pml/time-and-frequency-division
[^vlf-it-alpha]: T. Jacobsen, "The Russian VLF Navaid System, Alpha, RSDN-20", 2000, http://www.vlf.it/alphatrond/alpha.htm
[^gu-2020]: W. Gu et al., "Alpha Transmitter Signal Reflection and Triggered Emissions", Geophysical Research Letters 47 (2020), https://doi.org/10.1029/2020GL090165
[^bipm-2025]: BIPM, Annual Report on Time Activities, "Time signals", 2025, https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)