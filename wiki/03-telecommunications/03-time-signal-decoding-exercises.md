---
type: Tutorial
title: MSF, DCF77 and Beta Time Signals — Practical Exercises
description: Decoding exercises with real recordings made in Portugal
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

# Time Signal Decoding — Practical Exercises

Exercises with the MSF (60 kHz) and DCF77 (77.5 kHz) time signals received in
Portugal. The formats are described in [MSF time code](03-msf-time-code.md) [^npl-msf-spec]
and [DCF77 time code](03-dcf77-time-code.md) [^ptb-dcf77-code]. The same work is done step
by step in Lab 4.

## Exercise 1: find the stations

![Spectrum and waterfall from 55 to 80 kHz](../assets/time-signals/band_overview_en.png)

1. Which two peaks are the time signals?
2. Which other frequencies carry a continuous signal?

## Exercise 2: decode one MSF minute by hand

![MSF code](../assets/time-signals/msf_code_en.svg)

![MSF pulses](../assets/time-signals/msf_signal_en.svg)

![One MSF minute without labels](../assets/time-signals/msf_minute_exercise_en.png)

Read bits A and B of each second (carrier off means 1) and find the date and time.
Check the minute identifier and the four parity bits.

## Exercise 3: decode one DCF77 minute by hand

![DCF77 code](../assets/time-signals/dcf77_code_en.svg)

![DCF77 pulses](../assets/time-signals/dcf77_signal_en.svg)

![One DCF77 minute without labels](../assets/time-signals/dcf77_minute_exercise_en.png)

This is the same minute as in exercise 2. Read one bit per second, decode the date and
time and check P1, P2 and P3. Why is the hour different from the MSF one?

## Exercise 4: decode with Python

Run this from the folder of the English notebooks:

```python
import soundfile as sf
from utils import (
    carrier_envelope,
    decode_dcf77_bitstream,
    decode_msf_bitstream,
    extract_dcf77_bits_from_envelope,
    extract_msf_bits_from_envelope,
)

signal, fs = sf.read("../../media/lab04/timesignals_20110202.wav")

msf = carrier_envelope(signal, fs, 60000)
for start, bit_a, bit_b in extract_msf_bits_from_envelope(msf):
    result = decode_msf_bitstream(bit_a, bit_b)
    print(start, result["datetime"], result["parity"])

dcf77 = carrier_envelope(signal, fs, 77500)
for start, bits in extract_dcf77_bits_from_envelope(dcf77):
    result = decode_dcf77_bitstream(bits)
    print(start, result["datetime"], result["parity"])
```

A result is only reliable when every parity check is `True`. A fading signal can flip
a single bit and give a wrong time.

## Exercise 5: a recording you have not seen

Change the file name to `msf_20170505.wav`, recorded on the night of 5 May 2017.
Predict the difference between the MSF and DCF77 hours before running the code.

## Exercise 6: the Russian Beta system

The schedule is in [Beta time signals](03-beta-time-signals.md).

![53 minutes of Beta transmissions](../assets/time-signals/beta_20170828_schedule_en.png)

1. In what order do the frequencies appear, and how long does each one last?

![Station identification in Morse code](../assets/time-signals/beta_20170828_morse_en.png)

2. Decode the Morse code. Which station is it?

![Time pulses](../assets/time-signals/beta_20170828_time_en.png)

3. How often does a longer pulse appear?

## Solutions

1. MSF at 60 kHz and DCF77 at 77.5 kHz.
2. [MSF solution](../assets/time-signals/msf_minute_solution_en.png): 2 February 2011, 16:28 UK time.
3. [DCF77 solution](../assets/time-signals/dcf77_minute_solution_en.png): 2 February 2011, 17:28 CET. CET is one
   hour ahead of UK time.
4. MSF: 16:28 and 16:29. DCF77: 17:28.
5. MSF 5 May 2017, 23:01 (British Summer Time). DCF77 6 May 2017, 00:01 (CEST).
6. 25.0, 25.1, 25.5, 23.0 and 20.5 kHz. The station is RJH69, sent twice. A longer pulse
   appears every second, ten short intervals apart.

## Related Concepts

- [Time signal observations](03-time-signal-observations.md)
- [Beta time signals](03-beta-time-signals.md)

[^npl-msf-spec]: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
[^ptb-dcf77-code]: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
