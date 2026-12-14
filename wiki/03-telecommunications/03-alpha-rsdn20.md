---
type: Reference
title: Russian Alpha (RSDN-20) Navigation System
description: How the Alpha hyperbolic navigation signals work and how to recognise them in a recording
okf_version: "0.3"
generated:
  by: agent:claude-opus-5-5
  at: "2026-12-13T23:00:00Z"
status: draft
tags: [alpha, rsdn-20, navigation, vlf, hyperbolic-navigation]
sources:
  - id: jacobsen-alpha
    resource: http://www.vlf.it/alphatrond/alpha.htm
    title: The Russian VLF Navaid System, Alpha, RSDN-20
    author: Trond Jacobsen
    last_modified: "2000-07-07"
    classification: source:community
  - id: gu-2020
    resource: https://doi.org/10.1029/2020GL090165
    title: Alpha Transmitter Signal Reflection and Triggered Emissions
    author: W. Gu, L. Chen, Z. Xia, X. An, R. B. Horne (Geophysical Research Letters, 47, e2020GL090165)
    last_modified: "2020-11-01"
    classification: source:official-publication
---

# Russian Alpha (RSDN-20) Navigation System

In a VLF spectrogram between 11.9 and 14.9 kHz there are short dashes that repeat every
3.6 seconds. They are the signals of **Alpha**, or RSDN-20, a Russian radio navigation
system working since 1968 [^jacobsen-alpha]. This page explains how it works and how to
recognise it in our own recording.

## How hyperbolic navigation works

The transmitters send pulses in exact synchrony. A receiver measures the delay between
the pulses of two transmitters, which tells it the **difference** between its distances
to them. The points with the same difference of distances form a hyperbola; a second
pair of transmitters gives a second hyperbola, and the receiver is where they cross.

The delay is measured as a phase difference. One cycle of phase corresponds to one
wavelength, $\lambda = c/f$: about 25 km at F1. Comparing two frequencies gives a much
longer wavelength, $c/(F2-F1) \approx 403$ km, which tells the receiver which cycle it is
in [^jacobsen-alpha].

## Frequencies

Every frequency is derived from $F_0 = 1\,000\,000/1344 \approx 744.05$ Hz
[^jacobsen-alpha]:

| Name | Value (Hz) | Rule |
|------|-----------:|------|
| F1 | 11 904.762 | 16 × F0 |
| F2 | 12 648.810 | 17 × F0 |
| F3 | 14 880.952 | 20 × F0 |
| F3p | 14 881.091 | F3 + 5/36 Hz |
| F4 | 12 090.774 | 260/16 × F0 |
| F5 | 12 044.271 | 259/16 × F0 |

## The 3.6 second cycle

Each cycle has six segments of 0.6 s: a pulse of 0.4 s and 0.2 s of silence. In each
segment every station sends one frequency or nothing [^jacobsen-alpha]:

| Station | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Novosibirsk | F1 | F2 | F3 | F3p | | |
| Krasnodar | F3 | | F1 | F2 | | |
| Khabarovsk | | F3 | F2 | F1 | | |
| Revda | F2 | F4 | | F3p | F1 | F3 |
| Seyda | | F1 | F5 | F3p | F3 | F2 |

Observations from satellites show the same pattern: pulses of 0.4 s repeating every
3.6 s, with F2 sent 0.6 s after F1 by Novosibirsk [^gu-2020].

## Transmitters

Positions given by Jacobsen [^jacobsen-alpha], and distance to our receiving site at
Serra do Montemuro, Portugal:

| Station | Latitude | Longitude | Distance |
|---|---|---|---:|
| Novosibirsk | 55° 45′ 22″ N | 84° 26′ 52″ E | 6484 km |
| Krasnodar | 45° 24′ 18″ N | 38° 09′ 29″ E | 3714 km |
| Khabarovsk (Elban) | 50° 04′ 24″ N | 136° 36′ 24″ E | 9309 km |
| Revda | 68° 02′ 08″ N | 34° 41′ 00″ E | 3919 km |
| Seyda | 39° 28′ 16″ N | 62° 43′ 07″ E | 5825 km |

In 2000 Jacobsen, in Norway, received Krasnodar, Revda and Novosibirsk, and thought
Seyda was probably not active [^jacobsen-alpha]. A 2020 study describes the system as
three stations: Krasnodar, Novosibirsk and Khabarovsk [^gu-2020].

## What our recording shows

Recording of 2 February 2011, Miradouro de São Cristóvão, Serra do Montemuro, with the
loop antenna in the east–west direction (`labs/media/lab05/alpha_20110202.wav`).

**The three frequencies.** F1, F2 and F3 stand clearly above the noise; F4 and F5, the
frequencies of Revda and Seyda, do not. The lines at exactly 12.0 and 15.0 kHz are not
Alpha.

![Average spectrum from 11.6 to 15.2 kHz](../assets/alpha/alpha_band_en.png)

**The pulses.** Two cycles of the recording, in the style of the first figure of
Jacobsen. The vertical lines are lightning discharges.

![Two cycles of Alpha pulses](../assets/alpha/alpha_pulses_en.png)

**The average cycle.** Averaging the 3.6 s cycles makes the noise smaller and the pulses
clearer. Segments 1 to 4 carry pulses, segments 5 and 6 are silent.

![Average of the 3.6 s cycles](../assets/alpha/alpha_epoch_en.png)

Comparing with the table: segment 1 has F1 and F3, segment 2 F2, segment 3 F1 and F3,
segment 4 F2 and F3. This is exactly Novosibirsk (F1, F2, F3, F3p) plus Krasnodar (F3,
–, F1, F2). No pulse of Khabarovsk, Revda or Seyda is present. Lab 5 does this
comparison step by step.

## Where are we?

Novosibirsk is 2770 km farther from our receiver than Krasnodar. The red line joins all the
places where that difference is the same: our line of position. Hearing a third station would
give a second line, and the receiver is where they cross. The lines from Portugal cross at a
small angle, because all the stations lie towards the east, so a small error along one line
moves the crossing a long way.

![Lines of position for the Alpha stations](../assets/alpha/alpha_lines_en.png)

## Daily phase jumps

Every day at 2100 UTC all stations shift their phase at the same moment: 51.4° for F2,
102.9° for F3 and 154.3° for F1. A day does not contain a whole number of carrier
cycles, so the shift brings the phase back to the same starting value
[^jacobsen-alpha].

## Related Concepts

- [Time signal observations](03-time-signal-observations.md)
- [Beta time signals](03-beta-time-signals.md)

[^jacobsen-alpha]: T. Jacobsen, "The Russian VLF Navaid System, Alpha, RSDN-20", 2000, http://www.vlf.it/alphatrond/alpha.htm
[^gu-2020]: W. Gu et al., "Alpha Transmitter Signal Reflection and Triggered Emissions", Geophysical Research Letters 47 (2020), https://doi.org/10.1029/2020GL090165
