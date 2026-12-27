---
type: Log
title: VLF-LAB Wiki Change Log
description: Chronological history of changes to the OKF bundle
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
status: draft
---

# Change Log

## 2026-12-12 - Bundle Initialization

### Added
- Root `index.md` with bundle metadata and structure
- Root `log.md` for change tracking
- Subdirectory structure per OKF §3:
  - `01-fundamentals/` - Signal theory fundamentals
  - `02-vlf-physics/` - VLF propagation physics
  - `03-telecommunications/` - Telecommunications systems
  - `04-signal-processing/` - Practical DSP techniques
  - `05-hardware/` - Receiver hardware and antennas
  - `06-education/` - STEAM pedagogical resources
  - `assets/` - Diagrams, spectra, code snippets

### Source
- OKF v0.3 Specification [^okf-spec]

[^okf-spec]: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md

---

## 2026-12-12 - Russian Beta (RJH) Time Signal System Added

### Added
- `03-beta-time-signals.md` — Complete technical reference for Russian Beta VLF time signal system (6 stations, 5 frequencies, 2 sequence types, Morse ID, 10 pps time code, FSK)
- `03-beta-time-signals-pt.md` — Portuguese translation with identical structure, `x-translation-of` linking
- `03-time-signal-observations.md` updated — Added Beta band coverage (distances to RJH stations, Beta-specific spectrograms)
- `03-time-signal-observations-pt.md` — Portuguese translation with identical structure
- `03-time-signal-decoding-exercises.md` updated — Added Exercises 5 & 6 for Beta spectrogram analysis and Morse/sequence detection
- `03-time-signal-decoding-exercises-pt.md` — Portuguese translation with identical structure
- Updated `03-telecommunications/index.md` — Added Beta concept entry, 6 stations to major stations table, new source `vlf-it-beta`
- Updated `wiki-agent.md` — Enforced bilingual consistency rule (mandatory PT mirror for all EN concepts)

### Generated Assets
- `assets/time-signals/avelinha_beta_full.png` — Avelinha 20–26 kHz full band (first 5 min)
- `assets/time-signals/avelinha_beta_25khz.png` — Avelinha 25.0 kHz zoom
- `assets/time-signals/avelinha_beta_20_5khz.png` — Avelinha 20.5 kHz zoom (RJH63 FSK)
- `assets/time-signals/logfile1_beta_full.png` — logfile1 20–26 kHz full band (first 5 min)
- `assets/time-signals/logfile1_beta_25khz.png` — logfile1 25.0 kHz zoom
- `assets/time-signals/logfile1_beta_20_5khz.png` — logfile1 20.5 kHz zoom

### Sources
- [^vlf-it-beta] Trond Jacobsen, ALFLAB: "The Russian VLF time-signal stations, Beta" (http://www.vlf.it/russianvlf/russianvlf.htm)
- [^air-radiorama-beta] air-radiorama.blogspot.com: "Checking Russian Beta VLF frequency and time signals"
- [^imvpfri] VNIIFTRI Institute of Metrology for Time and Space
- [^wun-club] Worldwide Utility News Club
- VLF-LAB archive recordings: Avelinha (2017-05-05), logfile1 (2011-02-02)

[^vlf-it-beta]: http://www.vlf.it/russianvlf/russianvlf.htm
[^air-radiorama-beta]: https://air-radiorama.blogspot.com/2017/07/checking-russian-beta-vlf-frequency-and.html
[^imvpfri]: https://www.vniiiftri.ru/
[^wun-club]: https://www.wunclub.com/

---

## 2026-12-13 - Russian Alpha (RSDN-20) Navigation System Added

### Added
- `03-alpha-rsdn20.md` — Complete technical reference for Russian Alpha/RSDN-20 VLF hyperbolic navigation system (5 stations, 8 frequencies, 3.6 s epoch, phase measurement)
- `03-alpha-rsdn20-pt.md` — Portuguese translation with identical structure, `x-translation-of` linking
- `03-time-signal-observations.md` updated — Added Alpha band recording (g6.wav), 10 spectrograms, legacy analysis products
- `03-time-signal-observations-pt.md` — Portuguese translation with identical structure
- Updated `03-telecommunications/index.md` — Added Alpha concept entry, 5 stations to major stations table, new source `vlf-it-alpha`
- `labs/notebooks/en/Lab05 - ALPHA.ipynb` — Comprehensive Alpha navigation analysis notebook (6 exercises)
- `labs/notebooks/pt/Lab05 - ALPHA.ipynb` — Portuguese translation with identical structure

### Generated Assets
- `assets/time-signals/g6_alpha_full.png` — g6 10–16 kHz full Alpha band
- `assets/time-signals/g6_alpha_F1_11_905.png` through `g6_alpha_F8_15_625.png` — 9 frequency zooms
- `assets/time-signals/g6_alpha_epoch_detail.png` — 3.6 s epoch structure (first 20 s)

### Sources
- [^vlf-it-alpha] Trond Jacobsen, ALFLAB: "The Russian VLF Navaid System, Alpha, RSDN-20" (http://www.vlf.it/alphatrond/alpha.htm)
- [^wikipedia-alpha] Wikipedia: "Alpha (navigation system)"
- An IEEE source "Russian Alpha Navigation System" was listed here with a DOI that does not exist; removed on 2026-12-14.
- VLF-LAB legacy archive: g6.wav (2011-02-02, Avelinha observatory)

[^vlf-it-alpha]: http://www.vlf.it/alphatrond/alpha.htm
[^wikipedia-alpha]: https://en.wikipedia.org/wiki/Alpha_(navigation)

---

## 2026-12-13 - Time-signal figures rebuilt

- All figures in `assets/time-signals/` are now built by the scripts in `figures/`, in
  English and Portuguese. The earlier Beta and Alpha spectrograms listed above were blank
  and were removed, together with duplicate and superseded figures.
- The exercise and observation pages were rewritten from the recordings themselves:
  earlier expected outputs, sample rates, durations and distances were wrong. Their
  `verified` entries were removed, so both pages are `draft` again.


## 2026-12-13 - 03-telecommunications sources reviewed

### Changed
- `03-alpha-rsdn20` (EN/PT) rewritten around our recording of 2 February 2011, with the figures in
  `assets/alpha/` built by `figures/alpha.py`; sources: Jacobsen (vlf.it) and Gu et al. 2020 (GRL).
  The invented DOI and the wrong recording site were removed.
- `03-beta-time-signals` (EN/PT): stations, schedules and pulses from the BIPM annual reports
  (2017, 2025); the 2001 sequence from Jacobsen kept as history.
- `03-msf-time-code`: sources NPL and BIPM only; the unsupported leap-second rule and operator name
  removed; status back to draft. New `03-msf-time-code-pt`.
- `03-dcf77-time-code`: sources PTB (two pages and PTTI 2011) and BIPM; the unverified 50 kW and
  coverage claims removed; operator corrected to Media Broadcast GmbH; status back to draft.
  New `03-dcf77-time-code-pt`.
- `index`: invented DOI source removed, Beta call signs from BIPM, planned pages marked planned.
- `03-time-signal-observations` (EN/PT): the 2011 recordings were made at Miradouro de São
  Cristóvão, Serra do Montemuro, not at Avelinha.

## 2026-12-14 - Lines of position

### Added
- `03-alpha-rsdn20` (EN/PT): section on lines of position, with `assets/alpha/alpha_lines_{en,pt}.png`
  built by `figures/alpha.py` from the coordinates in `labs/utils.py`.

## 2026-12-14 - RDL and frequency shift keying

### Added
- `03-rdl-fsk` (EN/PT): the Russian Navy signal RDL, Morse by frequency shift keying and the
  message decoded from the recording of 30 June 2011, with figures in `assets/rdl/` built by
  `figures/rdl.py`. No official or academic source was found; the page uses community
  sources (UDXF, Signal Identification Wiki, Wikipedia list, vlf.it, G4CNN).
- `index`: RDL row and page entry. `03-beta-time-signals` (EN/PT): link to the RDL page.

## 2026-12-14 - DOIs corrected

### Fixed
- `01-fundamentals/index`: the source "Digital Filtering of Signals" (DOI of another paper)
  replaced by Shannon 1949 for the Nyquist frequency; Oppenheim and Schafer removed (no DOI),
  with the time-frequency row that cited it.
- `02-vlf-physics/index`: Wait now cites the VLF modes chapter of the 1970 edition; Budden and
  Hargreaves point to their Cambridge University Press DOIs.
- This log: the Alpha IEEE source with a non-existent DOI removed.

## 2026-12-14 - Reliable sources (roadmap 3)

### Removed
- `verified` entries with `human:vlf-lab-team` from ten pages: they were written by agents at
  the same time as the pages, not by a person. `log.md` is `draft` again.
- Tables listing pages, files and functions that do not exist (`01` to `06` indexes); planned
  topics are now plain text.
- Sources that were never opened or never cited: Wait, Budden, Hargreaves, NOAA SWPC and
  vlf.it (`02-vlf-physics`); ITU Radio Regulations, ARRL Handbook, NIST and Natural Radio Lab
  (`03-telecommunications`); ARRL Antenna Book and IEEE (`05-hardware`); NGSS (`06-education`).
- `02-vlf-physics/index`: the first-mode cut-off frequency and the solar flare amplitude rows,
  which no opened source supports.

### Changed
- `01-fundamentals/index`: the Nyquist frequency and bin spacing checked in Shannon (1949,
  Theorem 1) and Smith (chapter 9.1), with footnote definitions.
- `02-vlf-physics/index`: D-region heights and Wait parameters from Thomson, Clilverd and
  Rodger (2025) and Thomson, Clilverd and McRae (2007).
- `03-telecommunications/index`: DCF77, MSF, WWVB, JJY and BPC from the BIPM 2025 time-signal
  report, marked as LF stations.
- `04-signal-processing/index`: table of the functions that exist in `labs/utils.py` and the
  tests that check them, with the NumPy and SciPy pages they use.
- `06-education/index`: STEAM table matched to the five labs.

### Added
- `AGENTS.md`: rules for agents working on the wiki, moved from `.kilo/agent/wiki-agent.md`.

## 2026-12-15 - Figures for Lab 4, Lab 5 and Lab 6

### Added
- `assets/alpha/`: `hyperbolic_difference`, `hyperbolic_fix`, `hyperbolic_lanes` and
  `alpha_lanes_europe` (EN/PT), built by `figures/hyperbolic.py`, and `alpha_receivers_map`
  (EN/PT), built by `figures/station_maps.py`. Used by Lab 5; not yet in a wiki page.
- `assets/rdf/`: five diagrams of direction finding with crossed loops (EN/PT), built by
  `figures/rdf.py`. Used by Lab 6.
- `assets/time-signals/leap_second_map` (EN/PT), built by `figures/station_maps.py`: the
  Slagelse receiver with DCF77, MSF and HBG. Used by Lab 4.
- `AGENTS.md`: every concept or method has a figure, and every new station a map.

## 2026-12-15 - Loran-C figures

### Added
- `assets/loran/`: `loran_sequence` (EN/PT), built by `figures/loran.py`, and `loran_map`
  (EN/PT), built by `figures/station_maps.py`: the transmission sequence of a Loran-C chain
  and the Lessay and Sylt chains with the receiver in Slagelse. Used by Lab 5, section 5;
  not yet in a wiki page.

## 2026-12-26 - Writing rules

### Added
- `AGENTS.md`: figures use the colour palette defined in the root `AGENTS.md`.
- `AGENTS.md`: section "Writing", which points to the new writing rules in the root
  `AGENTS.md` (structure and logical order of ideas), adapted from Kording and Mensh (2016).

## 2026-12-26 - One loop, four positions

### Added
- `assets/rdf/`: `rdf_four_setup`, `rdf_four_map`, `rdf_four_positions` and `rdf_four_steps`
  (EN/PT), built by `figures/four_positions.py`: direction finding with a single loop turned
  to four positions (Avelinha, 25 February 2011). Used by Lab 6, section 2; not yet in a
  wiki page.

## 2026-12-27 - VLF introduction figures

### Added
- `assets/vlf/`: `vlf_waveguide` (the wave between the ground and the ionosphere, by day and
  by night) and `vlf_azimuth` (distance and azimuth of DHO38 on a map centred on Viseu)
  (EN/PT), built by `figures/vlf_intro.py`. Used by Lab 2; not yet in a wiki page.
