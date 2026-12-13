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
  - id: russian-alpha
    resource: https://doi.org/10.1109/LAWP.2019.2920000
    title: Russian Alpha Navigation System
    author: Various
    last_modified: "2019-06-01"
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
| `morse-code-vlf.md` | Reference | draft | CW telegraphy, bandwidth, keying methods |
| `time-signal-stations.md` | Reference | draft | DCF77, MSF, WWVB, JJY, BPC — formats, schedules |
| [03-msf-time-code.md](03-msf-time-code.md) | Reference | stable | MSF 60 kHz time/date code: bit allocation, BCD, DUT1, parity |
| [03-dcf77-time-code.md](03-dcf77-time-code.md) | Reference | stable | DCF77 77.5 kHz time/date code: AM coding, BCD, zone bits, parity |
| [03-beta-time-signals.md](03-beta-time-signals.md) | Reference | draft | Russian Beta (RJH) VLF time signal system: frequencies, sequences, Morse ID, FSK |
| [03-alpha-rsdn20.md](03-alpha-rsdn20.md) | Reference | draft | Russian Alpha (RSDN-20) VLF hyperbolic navigation: frequencies, sequences, phase measurement |
| [03-time-signal-decoding-exercises.md](03-time-signal-decoding-exercises.md) | Tutorial | stable | Hands-on decoding exercises with real VLF recordings |
| [03-time-signal-observations.md](03-time-signal-observations.md) | Reference | stable | Catalog of VLF time signal recordings with metadata |
| `submarine-comms.md` | Reference | draft | NATO, US, Russian systems, ELF/VLF, modulation |
| `alpha-navigation.md` | Reference | draft | Russian RSDN-20/Alpha, phase-difference navigation |
| `omega-navigation.md` | Reference | draft | Historical Omega system (decommissioned 1997) |
| `itu-allocations.md` | Standard | draft | ITU-R RR Article 5, VLF band allocations |
| `signal-identification.md` | Tutorial | draft | Waterfall recognition, baud rate, modulation ID |
| `station-database.md` | Reference | draft | Active/inactive stations, frequencies, locations |

## Major VLF Stations

| Station | Frequency | Location | Type | Source |
|---------|-----------|----------|------|--------|
| DCF77 | 77.5 kHz | Mainflingen, DE | Time signal | [^itu-rr] |
| MSF | 60.0 kHz | Anthorn, UK | Time signal | [^itu-rr] |
| WWVB | 60.0 kHz | Fort Collins, US | Time signal | [^nist-time] |
| JJY | 40.0/60.0 kHz | Japan | Time signal | [^itu-rr] |
| BPC | 68.5 kHz | Shangqiu, CN | Time signal | [^itu-rr] |
| Alpha (RSDN-20) | 11.9–15.6 kHz | Russia | Navigation | [^russian-alpha] |
| **RJH63** | **25.0/25.1/25.5/23.0/20.5 kHz** | **Krasnodar, RU** | **Time signal (Beta)** | [^vlf-it-beta] |
| **RJH66** | **25.0/25.1/25.5/23.0/20.5 kHz** | **Bishkek, KG** | **Time signal (Beta)** | [^vlf-it-beta] |
| **RJH69** | **25.0/25.1/25.5/23.0/20.5 kHz** | **Molodechno, BY** | **Time signal (Beta)** | [^vlf-it-beta] |
| **RJH77** | **25.0/25.1/25.5/23.0/20.5 kHz** | **Arkhangelsk, RU** | **Time signal (Beta)** | [^vlf-it-beta] |
| **RJH99** | **25.0/25.1/25.5/23.0/20.5 kHz** | **Nizhny Novgorod, RU** | **Time signal (Beta)** | [^vlf-it-beta] |
| **RAB99** | **25.0/25.1/25.5/23.0/20.5 kHz** | **Khabarovsk, RU** | **Time signal (Beta)** | [^vlf-it-beta] |
| **Novosibirsk (Alpha)** | **11.9/12.6/14.9/14.9p kHz** | **Novosibirsk, RU** | **Navigation (Alpha Master)** | [^vlf-it-alpha] |
| **Krasnodar (Alpha)** | **11.9/12.6/14.9 kHz** | **Krasnodar, RU** | **Navigation (Alpha)** | [^vlf-it-alpha] |
| **Revda (Alpha)** | **11.9/12.1/12.6/14.9/14.9p kHz** | **Revda, RU** | **Navigation (Alpha)** | [^vlf-it-alpha] |
| **Khabarovsk (Alpha)** | **11.9/12.6/14.9 kHz** | **El'ban, RU** | **Navigation (Alpha)** | [^vlf-it-alpha] |
| **Seyda (Alpha)** | **11.9/12.0/12.6/14.9/14.9p kHz** | **Seyda, TM** | **Navigation (Alpha)** | [^vlf-it-alpha] |

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)