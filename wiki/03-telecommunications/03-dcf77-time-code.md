---
type: Reference
title: DCF77 77.5 kHz Time Signal Specification
description: Complete technical specification for the DCF77 time and date code transmitted from Mainflingen, Germany
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T15:30:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T15:30:00Z"
status: stable
tags: [dcf77, time-signal, 77.5khz, ptb, germany, bcd, amplitude-modulation, cet, cest]
sources:
  - id: ptb-dcf77-code
    resource: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
    title: DCF77 time code
    author: Physikalisch-Technische Bundesanstalt
    last_modified: "2026-12-01"
    classification: source:official
  - id: ptb-dcf77-am
    resource: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-amplitude-modulation.html
    title: DCF77 amplitude modulation
    author: Physikalisch-Technische Bundesanstalt
    last_modified: "2026-12-01"
    classification: source:official
  - id: ptb-dcf77-ptti
    resource: https://www.ptb.de/cms/fileadmin/internet/fachabteilungen/abteilung_4/4.4_zeit_und_frequenz/pdf/2012_Piester_ProcPTTI2011.pdf
    title: Time and Frequency Broadcast with DCF77 (PTTI 2011)
    author: Piester, D., Bauch, A., Becker, J., Hoppmann, A.
    last_modified: "2012-01-01"
    classification: source:official-publication
  - id: stevenvh-dcf77
    resource: https://stevenvh.net/electronics/dcf77.php
    title: DCF77 - Time signal decoding
    author: Steven V.H.
    last_modified: "2026-11-01"
    classification: source:community
---

# DCF77 77.5 kHz Time Signal Specification

Technical specification for Germany's DCF77 standard frequency and time signal broadcast from Mainflingen (50°01'N, 9°00'E), operated by T-Systems under contract to PTB.

## Signal Characteristics

| Parameter | Value | Source |
|-----------|-------|--------|
| Frequency | 77.5 kHz | [^ptb-dcf77-code] |
| Frequency accuracy | ±1×10⁻¹² (traceable to UTC(PTB)) | [^ptb-dcf77-ptti] |
| Radiated power | 50 kW (nominal) | [^ptb-dcf77-ptti] |
| Modulation | AM, carrier reduced to ~15% | [^ptb-dcf77-am] |
| Time reference | UTC(PTB) | [^ptb-dcf77-ptti] |
| Coverage | Central/Western Europe | [^ptb-dcf77-code] |

## Modulation Scheme

**Amplitude modulation** with second marks [^ptb-dcf77-am]:

- At start of each second (except second 59): carrier amplitude reduced phase-synchronously to ~15% for:
  - **0.1 s** → logic **0**
  - **0.2 s** → logic **1**
- Residual 15% carrier allows continuous frequency reference
- Falling edge defines second boundary (accuracy <0.01 µs vs UTC(PTB)) [^ptb-dcf77-ptti]
- **Second 59**: No amplitude reduction (sync marker, identifies minute start)

## Bit Allocation (59 bits + sync, 1 bit per second)

### Preamble & Control Bits

| Second | Bit | Name | Meaning |
|--------|-----|------|---------|
| 0 | M | Minute start | Always 0 (0.1 s reduction) |
| 1-14 | — | Reserved | Weather data (MeteoTime), civil protection (BBK) [^ptb-dcf77-ptti] |
| 15 | R | Reserve antenna | 0=inactive, 1=active |
| 16 | A1 | DST announcement | 1 during hour before CET↔CEST change |
| 17 | Z1 | Time zone bit 1 | CET: 0, CEST: 1 |
| 18 | Z2 | Time zone bit 2 | CET: 1, CEST: 0 |
| 19 | A2 | Leap second announcement | 1 during hour before leap second |
| 20 | S | Time info start | Always 1 |

**Time zone decoding**: CET (UTC+1) is `Z1=0, Z2=1`; CEST (UTC+2) is `Z1=1, Z2=0` [^ptb-dcf77-code]

### Time Information (BCD)

| Seconds | Field | Weights | Range | Notes |
|---------|-------|---------|-------|-------|
| 21-27 | Minutes | 1,2,4,8,10,20,40 | 00-59 | 7 bits |
| 28 | P1 | Parity | Even | Over bits 21-27 |
| 29-34 | Hours | 1,2,4,8,10,20 | 00-23 | 6 bits |
| 35 | P2 | Parity | Even | Over bits 29-34 |
| 36-41 | Day | 1,2,4,8,10,20 | 01-31 | 6 bits |
| 42-44 | Weekday | 1,2,4 | 1-7 | Mon=1, Sun=7 (ISO 8601) |
| 45-49 | Month | 1,2,4,8,10 | 01-12 | 5 bits |
| 50-57 | Year | 1,2,4,8,10,20,40,80 | 00-99 | 8 bits (last 2 digits) |
| 58 | P3 | Parity | Even | Over bits 36-57 |

### Sync & Leap Second

| Second | Bit | Meaning |
|--------|-----|---------|
| 59 | Sync | No pulse (minute boundary) |
| 59* | L | Leap second inserted (0.1 s pulse) |
| 60* | Sync | Sync after leap second |

*Only in leap second minutes [^ptb-dcf77-code].

## Parity Scheme (Even Parity)

| Parity Bit | Covers | Purpose |
|------------|--------|---------|
| P1 (bit 28) | Bits 21-27 | Minutes |
| P2 (bit 35) | Bits 29-34 | Hours |
| P3 (bit 58) | Bits 36-57 | Date + Weekday + Month + Year |

Even parity: sum of covered bits + parity bit = even [^ptb-dcf77-code].

## Leap Second Handling

Per PTB specification [^ptb-dcf77-code]:
1. 59th second mark (preceding 01:00:00 CET / 02:00:00 CEST): duration 0.1 s (binary 0)
2. Inserted 60th second mark: **no carrier reduction** (full carrier)
3. Negative leap second (omission): technically possible but probability negligible

## Decoding Algorithm (Pseudocode)

```python
def decode_dcf77_bitstream(bits):
    """
    bits: list of 60 bits (second 0-59), where bits[59] = None (no pulse)
    Returns: dict with time, date, zone, parity_ok, announcements
    """
    # Verify minute start
    assert bits[0] == 0  # M bit always 0

    # Control bits
    reserve_antenna = bits[15]
    dst_announce = bits[16]  # A1
    z1 = bits[17]  # Z1
    z2 = bits[18]  # Z2
    leap_announce = bits[19]  # A2
    assert bits[20] == 1  # S bit always 1

    # Time zone
    utc_offset = 2 if z1 else 1  # CET: Z1=0 Z2=1; CEST: Z1=1 Z2=0

    # BCD decode helper
    def bcd(bits, weights):
        return sum(b * w for b, w in zip(bits, weights))

    # Minutes (21-27)
    minute = bcd(bits[21:28], [1, 2, 4, 8, 10, 20, 40])
    p1_ok = (sum(bits[21:28]) + bits[28]) % 2 == 0

    # Hours (29-34)
    hour = bcd(bits[29:35], [1, 2, 4, 8, 10, 20])
    p2_ok = (sum(bits[29:35]) + bits[35]) % 2 == 0

    # Date (36-41)
    day = bcd(bits[36:42], [1, 2, 4, 8, 10, 20])

    # Weekday (42-44) - ISO 8601: Mon=1, Sun=7
    weekday = bcd(bits[42:45], [1, 2, 4])

    # Month (45-49)
    month = bcd(bits[45:50], [1, 2, 4, 8, 10])

    # Year (50-57) - last 2 digits
    year = bcd(bits[50:58], [1, 2, 4, 8, 10, 20, 40, 80])

    # Parity P3 (bit 58) over bits 36-57
    p3_ok = (sum(bits[36:58]) + bits[58]) % 2 == 0

    return {
        "datetime": (2000 + year, month, day, hour, minute),
        "weekday": weekday,  # 1=Mon..7=Sun
        "utc_offset_hours": utc_offset,
        "dst_announce": bool(dst_announce),
        "leap_announce": bool(leap_announce),
        "reserve_antenna": bool(reserve_antenna),
        "parity": {"P1": p1_ok, "P2": p2_ok, "P3": p3_ok},
        "sync_received": bits[59] is None,
    }
```

## Reception Notes
- Excellent groundwave coverage across Central Europe
- Skywave component causes diurnal phase variations
- Phase modulation (PM) also available for precision frequency transfer [^ptb-dcf77-ptti]
- Weather data (MeteoTime) in bits 1-14 since 2006 [^ptb-dcf77-ptti]
- Civil protection warnings planned for bits 1-14 (BBK) [^ptb-dcf77-ptti]