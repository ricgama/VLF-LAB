---
type: Reference
title: MSF 60 kHz Time Signal Specification
description: Complete technical specification for the MSF time and date code transmitted from Anthorn Radio Station, UK
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T15:30:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T15:30:00Z"
status: stable
tags: [msf, time-signal, 60khz, npl, uk, bcd, dut1, amplitude-modulation]
sources:
  - id: npl-msf-spec
    resource: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
    title: MSF 60 kHz Time and Date Code (NPL CTM001)
    author: National Physical Laboratory
    last_modified: "2019-03-01"
    classification: source:official
  - id: itu-r-tf2487
    resource: https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-TF.2487-2021-PDF-E.pdf
    title: ITU-R TF.2487-0 - Protection criteria for standard frequency and time signal services
    author: ITU Radiocommunication Bureau
    last_modified: "2021-01-01"
    classification: source:official
  - id: wikipedia-msf
    resource: https://en.wikipedia.org/wiki/Time_from_NPL_(MSF)
    title: Time from NPL (MSF) - Wikipedia
    author: Wikipedia contributors
    last_modified: "2026-10-24"
    classification: source:community
---

# MSF 60 kHz Time Signal Specification

Technical specification for the UK's MSF standard frequency and time signal broadcast from Anthorn Radio Station (54°55'N, 3°15'W), operated by Babcock International under contract to NPL.

## Signal Characteristics

| Parameter | Value | Source |
|-----------|-------|--------|
| Frequency | 60 kHz | [^npl-msf-spec] |
| Frequency accuracy | ±2×10⁻¹² | [^npl-msf-spec] |
| Radiated power | 15 kW (effective monopole) | [^npl-msf-spec] |
| Field strength | >10 mV/m at 100 km; >100 µV/m at 1000 km | [^npl-msf-spec] |
| Modulation | 100% AM (on-off keying) | [^npl-msf-spec] |
| Coverage | UK + northern/western Europe | [^npl-msf-spec] |
| Time reference | UTC(NPL) | [^npl-msf-spec] |

## Modulation Scheme

**Negative polarity bit signaling** (carrier OFF = logic 1, carrier ON = logic 0) [^npl-msf-spec]:

- **Second marker**: Minimum 500 ms carrier ON, followed by 100 ms carrier OFF
- **Minute marker (second 00)**: 500 ms carrier OFF (unique identifier)
- **Data seconds (01-59)**: 100 ms OFF + bit A (100 ms) + bit B (100 ms) + ≥700 ms carrier ON
- **Bit timing**: Bit A at 100-200 ms, Bit B at 200-300 ms after second start

If each second = ten 100 ms slots:
- Minute marker: `1111100000`
- Data seconds: `1AB0000000` (where A,B ∈ {0,1}) [^wikipedia-msf]

## Bit Allocation (60 bits per minute: 2 bits × 59 seconds + minute marker)

### Minute Identifier (bits 52A-59A)
```
Bit:  52A 53A 54A 55A 56A 57A 58A 59A
Val:   0   1   1   1   1   1   1   0
```
Sequence `01111110` uniquely identifies minute boundary [^npl-msf-spec].

### DUT1 Code (bits 01B-16B) — UT1 - UTC difference
Encoded in unary (thermometer code) [^npl-msf-spec]:

| DUT1 (ms) | Bits set to 1 |
|-----------|---------------|
| 0 | none |
| +100 to +800 | 01B-08B (consecutive from 01B) |
| -100 to -800 | 09B-16B (consecutive from 09B) |

Example: DUT1 = +0.5s → bits 01B-05B = 1 [^wikipedia-msf].

### Time & Date Code (BCD, bits 17A-51A) — UK civil time (UTC or UTC+1)

| Bits | Weight | Field | Range |
|------|--------|-------|-------|
| 17A-24A | 80,40,20,10,8,4,2,1 | Year | 00-99 |
| 25A-29A | 10,8,4,2,1 | Month | 01-12 |
| 30A-35A | 20,10,8,4,2,1 | Day of month | 01-31 |
| 36A-38A | 4,2,1 | Day of week | 0=Sun..6=Sat |
| 39A-44A | 20,10,8,4,2,1 | Hour | 00-23 |
| 45A-51A | 40,20,10,8,4,2,1 | Minute | 00-59 |

**Note**: Code transmitted in minute *preceding* the minute it describes [^npl-msf-spec].

### Parity Bits (odd parity)
| Bit | Covers |
|-----|--------|
| 54B | 17A-24A (Year) |
| 55B | 25A-35A (Month + Day) |
| 56B | 36A-38A (Day of week) |
| 57B | 39A-51A (Hour + Minute) |

### Summer Time Bits
| Bit | Meaning |
|-----|---------|
| 53B | DST change warning (set for 61 min before transition) |
| 58B | Summer Time in effect (1 = BST, 0 = UTC) |

## Leap Second Handling
- Positive leap second: zero bit inserted between seconds 16 and 17
- Negative leap second: second 16 deleted (only occurs when DUT1 positive)

## Decoding Algorithm (Pseudocode)

```python
def decode_msf_bitstream(bit_a, bit_b):
    """
    bit_a, bit_b: lists of 60 bits each (second 00-59)
    Returns: dict with time, date, DUT1, parity_ok, dst
    """
    # Verify minute marker
    assert bit_a[0] == 1 and bit_b[0] == 1

    # Minute identifier check (bits 52-59 of A)
    minute_id = bit_a[52:60]
    assert minute_id == [0, 1, 1, 1, 1, 1, 1, 0]

    # DUT1 from bits 1-16 of B
    dut1 = decode_dut1(bit_b[1:17])

    # BCD time/date from bits 17-51 of A
    year = bcd_to_int(bit_a[17:25], weights=[80, 40, 20, 10, 8, 4, 2, 1])
    month = bcd_to_int(bit_a[25:30], weights=[10, 8, 4, 2, 1])
    day = bcd_to_int(bit_a[30:36], weights=[20, 10, 8, 4, 2, 1])
    dow = bcd_to_int(bit_a[36:39], weights=[4, 2, 1])
    hour = bcd_to_int(bit_a[39:45], weights=[20, 10, 8, 4, 2, 1])
    minute = bcd_to_int(bit_a[45:52], weights=[40, 20, 10, 8, 4, 2, 1])

    # Parity checks
    parity = {
        "year": odd_parity(bit_a[17:25] + [bit_b[54]]),
        "date": odd_parity(bit_a[25:36] + [bit_b[55]]),
        "dow": odd_parity(bit_a[36:39] + [bit_b[56]]),
        "time": odd_parity(bit_a[39:52] + [bit_b[57]]),
    }

    dst_warning = bit_b[53]
    dst_active = bit_b[58]

    return {
        "datetime": (year, month, day, hour, minute),
        "dow": dow,
        "dut1": dut1,
        "parity": parity,
        "dst_warning": dst_warning,
        "dst_active": dst_active,
    }
```

## Reception Notes
- Best received with magnetic loop antenna or E-field probe
- Local interference (switching PSUs, LED lighting) major issue
- Signal strength varies diurnally (stronger at night)
- Scheduled maintenance at Anthorn (see NPL website for dates) [^npl-msf-spec]