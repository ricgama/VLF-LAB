---
type: Reference
title: Russian Beta VLF Time Signals
description: Stations, schedules and pulse format of the Russian Beta VLF time service, with a local recording
okf_version: "0.3"
generated:
  by: agent:claude-opus-5-5
  at: "2026-12-13T23:30:00Z"
status: draft
tags: [beta, rjh, time-signals, vlf, morse]
sources:
  - id: bipm-2025
    resource: https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
    title: BIPM Annual Report on Time Activities, Time signals (2025)
    author: Bureau International des Poids et Mesures
    last_modified: "2026-03-31"
    classification: source:official
  - id: bipm-2017
    resource: https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2017.pdf
    title: BIPM Annual Report on Time Activities, Time signals (2017)
    author: Bureau International des Poids et Mesures
    last_modified: "2018-03-31"
    classification: source:official
  - id: jacobsen-beta
    resource: http://www.vlf.it/russianvlf/russianvlf.htm
    title: The Russian VLF time-signal stations, Beta
    author: Trond Jacobsen
    last_modified: "2001-12-29"
    classification: source:community
---

# Russian Beta VLF Time Signals

**Beta** is the Russian VLF time signal service. Its transmitters send carriers and
pulses that a receiver uses to set its clock and to check its frequency. The service is
run by VNIIFTRI, the Russian institute of physical and radio-technical measurements in
Mendeleevo, Moscow region [^bipm-2025]. Test transmissions started in 1973
[^jacobsen-beta].

## Stations

Positions and schedules (UTC) reported to the BIPM [^bipm-2025]. The distance is measured
from our receiving area in northern Portugal.

| Station | Place | Position | Schedule (UTC) | Distance |
|---|---|---|---|---:|
| RJH-69 | Molodechno, Belarus | 54° 28′ N, 26° 47′ E | 07:06–07:47 | 2960 km |
| RJH-90 | Nizhni Novgorod, Russia | 56° 11′ N, 43° 57′ E | 08:06–08:47 | 4060 km |
| RJH-77 | Arkhangelsk, Russia | 64° 22′ N, 41° 35′ E | 09:06–09:47 | 4070 km |
| RJH-63 | Krasnodar, Russia | 44° 46′ N, 39° 34′ E | 11:06–11:40 | 3850 km |
| RJH-86 | Bishkek, Kyrgyzstan | 43° 03′ N, 73° 37′ E | 04:06–04:47, 10:06–10:47 | 6470 km |
| RAB-99 | Khabarovsk, Russia | 48° 30′ N, 134° 50′ E | 02:06–02:36, 06:06–06:36 | 9430 km |

All stations use the same five frequencies: 25.0, 25.1, 25.5, 23.0 and 20.5 kHz. Their
frequency is kept within 5 parts in 10¹² [^bipm-2025]. Older call signs such as RJH66
(Bishkek) and RJH99 (Nizhny Novgorod) appear in descriptions from 2001
[^jacobsen-beta]; the BIPM now lists RJH-86 and RJH-90 at these places [^bipm-2025].

## One transmission, minute by minute

Each transmission follows a fixed sequence. Jacobsen measured it in 2000–2001 for all
stations except Krasnodar, which uses a shorter sequence ending with 4 minutes of
frequency shift keying [^jacobsen-beta]:

| Minute | kHz | What is sent |
|---|---|---|
| 00–01 | 25.00 | phase adjustment |
| 01–06 | 25.00 | carrier only |
| 06–07 | 25.00 | **call sign in Morse code** |
| 07–10 | 25.00 | carrier only |
| 10–13 | 25.00 | 40 Hz modulation |
| 13–22 | 25.00 | **time pulses** |
| 22–25 | 25.00 | 40 Hz modulation |
| 25–30 | 25.10 | phase adjustment, then carrier only |
| 30–35 | 25.50 | phase adjustment, then carrier only |
| 35–41 | 23.00 | phase adjustment, then carrier only |
| 41–47 | 20.50 | phase adjustment, then carrier only |

The five frequencies follow each other, so a spectrogram of one transmission looks like a
staircase.

## Time pulses

The pulses have different lengths, so that a receiver can tell the seconds, the tens of
seconds and the minutes apart [^bipm-2025]:

| Pulse every | Length | Minutes |
|---|---|---|
| 0.025 s | 12.5 ms | 10–13 |
| 0.1 s | 25 ms | 13–22 |
| 1 s | 0.1 s | 13–22 |
| 10 s | 1 s | 13–22 |
| 1 min | 10 s | 13–22 |

At Krasnodar and Khabarovsk the same pulses are sent between minutes 9 and 20
[^bipm-2025].

## Our recording

A recording of 28 August 2017 made in Portugal follows one transmission from start to end.

![53 minutes of Beta transmissions](../assets/time-signals/beta_20170828_schedule_en.png)

At minute 6 the call sign RJH69 appears in Morse code, so the station is Molodechno.

![RJH69 identification in Morse code at 25 kHz](../assets/time-signals/beta_20170828_morse_en.png)

Seven minutes later come the time pulses.

![Time pulses at 25 kHz](../assets/time-signals/beta_20170828_time_en.png)

The Morse code is heard about 600 s after the start of the recording and the time
pulses about 7 minutes later, as the sequence predicts (minutes 6 and 13). In 2017 RJH-69 was scheduled
from 07:06 to 07:47 UTC [^bipm-2017], so the recording probably started at about
06:56 UTC.

## Related Concepts

- [Time signal observations](03-time-signal-observations.md)
- [Decoding exercises](03-time-signal-decoding-exercises.md)
- [Alpha navigation system](03-alpha-rsdn20.md)
- [RDL and Morse by frequency shift keying](03-rdl-fsk.md): navy messages sent by the same network

[^bipm-2025]: BIPM, Annual Report on Time Activities, "Time signals", information received February–March 2026, https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
[^bipm-2017]: BIPM, Annual Report on Time Activities, "Time signals", 2017, https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2017.pdf
[^jacobsen-beta]: T. Jacobsen, "The Russian VLF time-signal stations, Beta", 2001, http://www.vlf.it/russianvlf/russianvlf.htm
