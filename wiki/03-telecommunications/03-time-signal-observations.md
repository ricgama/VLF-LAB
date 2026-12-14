---
type: Reference
title: VLF Time Signal Observations
description: Receiving site and recordings used in the time-signal exercises
okf_version: "0.3"
generated:
  by: agent:claude-sonnet-5-5
  at: "2026-12-13T21:00:00Z"
status: draft
tags: [msf, dcf77, beta, time-signal, vlf-lab]
sources:
  - id: npl-msf-spec
    resource: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
    title: MSF 60 kHz Time and Date Code
    author: National Physical Laboratory
  - id: ptb-dcf77-code
    resource: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
    title: DCF77 time code
    author: Physikalisch-Technische Bundesanstalt
---

# VLF Time Signal Observations

Recordings used in the exercises, all made in Portugal with a sound card at 192 kHz,
mono, 16 bit.

## Receiving sites

| Site | Position | Recordings |
|------|----------|------------|
| Miradouro de São Cristóvão, Serra do Montemuro, 1130 m | 41.052° N, 7.928° W | 2 February 2011 |
| Avelinha, Portugal | 40.883° N, 8.112° W | 5 May 2017, 28 August 2017 |

The two sites are 24 km apart, so the distances and directions below, measured from
Avelinha, hold for both to within about 2%.

![Map of the site and transmitters](../assets/time-signals/station_map.png)

| Transmitter | Frequency | Distance | Azimuth |
|-------------|-----------|----------|---------|
| MSF (Anthorn) | 60 kHz | 1600 km | 11° |
| DCF77 (Mainflingen) | 77.5 kHz | 1671 km | 47° |
| RJH69 (Molodechno) | 25 kHz | 2973 km | 48° |

The format of the two time codes is given by NPL [^npl-msf-spec] and PTB [^ptb-dcf77-code].

## Recordings

The excerpts are in `labs/media/`; the table in its `README.md` gives the original file
and the time interval of each one.

| Excerpt | Recorded | Length | Content |
|---------|----------|--------|---------|
| `lab04/timesignals_20110202.wav` | 2 February 2011 | 125 s | MSF and DCF77, daytime, some fading |
| `lab04/msf_20170505.wav` | 5 May 2017 | 101 s | MSF and DCF77, night, very clean |
| `lab04/beta_20170828_morse.wav` | 28 August 2017 | 7 s | RJH69 identification |
| `lab04/beta_20170828_time.wav` | 28 August 2017 | 5 s | Beta time pulses |
| `lab04/rjh69_20170828.wav` | 28 August 2017 | 60 s | Beta at 25 kHz |
| `lab05/alpha_20110202.wav` | 2 February 2011 | 60 s | Alpha navigation band |

## Figures

Built by the scripts in the `figures/` folder of the repository.

![Spectrum and waterfall from 55 to 80 kHz](../assets/time-signals/band_overview_en.png)

The one-minute figures, with their solutions, are in the
[exercises](03-time-signal-decoding-exercises.md).

## Related Concepts

- [Decoding exercises](03-time-signal-decoding-exercises.md)
- [MSF time code](03-msf-time-code.md)
- [DCF77 time code](03-dcf77-time-code.md)
- [Beta time signals](03-beta-time-signals.md)
- [Alpha navigation system](03-alpha-rsdn20.md)

[^npl-msf-spec]: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
[^ptb-dcf77-code]: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
