---
type: Reference
title: RDL and Morse Code by Frequency Shift Keying
description: The Russian Navy VLF signal known as RDL, how frequency shift keying carries Morse code, and a message decoded from our 2011 recording
okf_version: "0.3"
generated:
  by: agent:claude-opus-5-5
  at: "2026-12-14T12:00:00Z"
status: draft
tags: [rdl, fsk, morse, russian-navy, vlf, krasnodar]
sources:
  - id: udxf-navy
    resource: https://www.udxf.nl/Russian%20navy.pdf
    title: Russian Navy, Voyenno-Morskoy Flot Rossii
    author: Fritz Nusser, Utility DXers Forum (UDXF)
    last_modified: "2020-12-01"
    classification: source:community
  - id: sigid-rdl
    resource: https://www.sigidwiki.com/wiki/RDL_VLF
    title: RDL VLF, Signal Identification Wiki
    author: Signal Identification Wiki contributors
    last_modified: "2026-12-14"
    classification: source:community
  - id: wiki-vlf-list
    resource: https://en.wikipedia.org/wiki/List_of_VLF_transmitters
    title: List of VLF transmitters
    author: Wikipedia contributors
    last_modified: "2026-12-12"
    classification: source:community
  - id: lutz-strange
    resource: http://www.vlf.it/harald/strangerec.htm
    title: Reception of strange signals with a PC
    author: Harald Lutz, www.vlf.it
    last_modified: "2001-08-05"
    classification: source:community
  - id: g4cnn-rdl
    resource: https://www.qsl.net/g4cnn/vlf/rdl.htm
    title: RDL
    author: John Sexton, G4CNN
    last_modified: "2026-12-14"
    classification: source:community
---

# RDL and Morse Code by Frequency Shift Keying

Radio listeners call **RDL** a Russian Navy VLF signal heard mostly on 18.1 kHz. Part of the
time it sends Morse code, and it does so without ever switching its carrier off: it jumps
between two frequencies. This is **frequency shift keying (FSK)**.

We found no official or academic description of RDL. Everything on this page comes from
radio listeners who publish their observations, and from our own recording.

## What listeners report

- **Place.** Lists of VLF transmitters put RDL at Krasnodar, Russia, on 18.1 kHz, at
  44°46′24″ N, 39°32′50″ E, with a central tower 425 m tall [^wiki-vlf-list]. A British
  listener describes it as "very strong in UK" [^g4cnn-rdl].
- **Frequencies.** 18.1, 21.1 and 27.3 kHz [^sigid-rdl]. In 2001 another listener
  noted RDL on 21.1 kHz as a "rarely active" transmitter, heard on 5 August 2001 "only for a
  few seconds" [^lutz-strange].
- **Two modes.** A fast FSK digital mode, used most of the time, and a slow FSK mode in
  Morse code, in clear text, with a call sign and numbers [^sigid-rdl].
- **One network, six transmitters.** The General Staff of the Russian armed forces has a VLF
  network of six transmitters, at the same places as the [Beta time signals](03-beta-time-signals.md).
  18.1 kHz is used only for FSK messages in Morse code or in the digital mode CIS 36/50, and
  only one station is on the air at a time [^udxf-navy].

The last point matters: in the Morse messages, RDL is a **call sign of the addressees**, used
"for short routine messages, for long 5FG messages and for Strategic Flash Messages"
[^udxf-navy]. RDL tells who the message is for. It does not tell which of the six
transmitters sent it.

## Two ways to send Morse code

A Morse key has two positions: down and up. A transmitter can show them in two ways.

![Morse key, on-off keying, frequency shift keying and the spectrogram they give](../assets/rdl/rdl_keying_en.svg)

- **On-off keying.** The carrier is on while the key is down and off while it is up. This
  is how SAQ in Grimeton sends Morse code (Lab 3).
- **Frequency shift keying.** The carrier never stops. Key down sends one frequency, the
  *mark*; key up sends a slightly different one, the *space*. The difference between them
  is the *shift*.

In a spectrogram, on-off keying gives one dashed line. FSK gives **two dashed lines that
take turns**: where one has a dash, the other has a gap.

To read FSK, a receiver asks at every moment: which of the two frequencies is stronger? If
it is the mark, the key is down.

## Our recording, 30 June 2011

We recorded RDL on 21.1 kHz at Miradouro de São Cristóvão, Serra do Montemuro, Portugal,
about 3850 km from Krasnodar, with a loop antenna and a sound card. A 60-second excerpt is in
[`labs/media/lab03/rdl_20110630.wav`](../../labs/media/lab03/rdl_20110630.wav).

### Two tones

![Spectrum of the recording: the space and mark peaks 74 Hz apart, and the French station FTA](../assets/rdl/rdl_tones_en.png)

| Quantity | Value |
|---|---:|
| Space (key up) | 21 061 Hz |
| Mark (key down) | 21 135 Hz |
| Shift | 74 Hz |
| Centre | 21 098 Hz |
| Length of a dot | about 70 ms |

The centre is close to 21.1 kHz. The mark is the higher frequency. A dot of 70 ms means
about 17 words per minute. The wide hump at 20.9 kHz is another transmitter, FTA in
Sainte-Assise, France [^wiki-vlf-list].

### The message

![Spectrogram of the RDL message in four rows of 11 seconds](../assets/rdl/rdl_message_en.png)

Comparing the strength of the two tones gives the key position, and the lengths of the
marks and gaps give the letters.

![Amplitude of the mark and the space, and the key down/up they give: R D L R D L](../assets/rdl/rdl_decoding_en.png)

The full recording holds the same message twice, after a line of `U`, between two
stretches of the fast digital mode:

```text
UUUUUUU XXX XXX RDL RDL 78309 93931 NANOSNIK 6424 5988 K
```

Each part matches the form that listeners describe for *xxx Strategic Flash Messages*
[^udxf-navy]:

| Part | Meaning reported by listeners |
|---|---|
| `UUUUUUU` | "transmission in your direction starts now" |
| `XXX XXX` | a flash message |
| `RDL RDL` | call sign of the addressees |
| `78309 93931` | groups of five figures |
| `NANOSNIK` | a code word, always a noun |
| `6424 5988` | groups that go with the code word |
| `K` | a reply is expected |

The same source quotes a message of this form received on 18.1 kHz on 12 April 2006:
`xxx xxx RDL RDL 25001 95801 brennyj 5369 1092 k` [^udxf-navy]. What the words and numbers
mean is secret.

## Try it

Lab 3, section C, loads the excerpt, measures the two tones and decodes the message with
`fsk_marks` and `decode_morse` from `labs/utils.py`. The figures on this page are made by
[`figures/rdl.py`](../../figures/rdl.py).

## Related Concepts

- [Russian Beta VLF time signals](03-beta-time-signals.md)
- [Time signal observations](03-time-signal-observations.md)
- [Alpha navigation system](03-alpha-rsdn20.md)

[^udxf-navy]: F. Nusser, "Russian Navy, Voyenno-Morskoy Flot Rossii", UDXF, final release June 2013, last update December 2020, sections 1.2.2, 1.2.3 and 1.9, https://www.udxf.nl/Russian%20navy.pdf
[^sigid-rdl]: Signal Identification Wiki, "RDL VLF", https://www.sigidwiki.com/wiki/RDL_VLF
[^wiki-vlf-list]: Wikipedia, "List of VLF transmitters", https://en.wikipedia.org/wiki/List_of_VLF_transmitters
[^lutz-strange]: H. Lutz, "Reception of strange signals with a PC", www.vlf.it, http://www.vlf.it/harald/strangerec.htm
[^g4cnn-rdl]: J. Sexton, G4CNN, "RDL", https://www.qsl.net/g4cnn/vlf/rdl.htm
