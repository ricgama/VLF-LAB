# VLF-LAB Roadmap

A visual guide to the science and technology of VLF observation for pre-university teachers
and students. It is built around real observations and signal analysis, explained with
pre-calculus whenever possible. Receiver and amplifier electronics come second.

The wiki converges to a **PDF book**. English is the primary language, Portuguese the
secondary one. Portuguese version: [roadmap-pt.md](roadmap-pt.md).

Tick a box in both files. Progress on the automatic checks:
`uv run python scripts/check.py --execute --online`.

## 0. Safe ground

- [x] Recover the two Lab05 notebooks (invalid JSON after an agent run)
- [x] Add `scripts/check.py`
- [x] Compare Lab05 with the last commit and restore what was lost (SPF articles and other links)
- [x] Review and commit the pending work (Lab04, Lab05, `utils.py`, `wiki/`)
- [x] Cut the large recordings to short excerpts
- [ ] Publish the original recordings elsewhere (for example Zenodo)
- [x] Record origin, date, station, receiver and licence of every recording
- [x] Stop tracking `vlf_lab.egg-info/` and ignore it
- [x] Add the `LICENSE` file announced in the README

## 1. Notebooks run from top to bottom

- [x] Make `from utils import *` work from the notebook folders
- [x] Fix media paths (`media/...` to `../../media/...`)
- [x] Find or replace the missing `Avelinha-5-5-2017-I.wav` and `RJH6928082017_sample_I.wav` under `media/time/`
- [x] Set the `python3` kernel in all notebooks
- [x] Fix wrong arguments (`nomes`, `limits`) and `Audio` calls without `rate`
- [x] Replace remote audio that returns HTTP 403 (Titanic example)
- [x] Fix the figures linked by Lab04 (`assets/time-signals/...`)
- [x] Replace the `jet` colormap in Lab05 with a project palette
- [x] Make the EN and PT versions of Lab01, Lab02 and Lab03 match cell by cell
- [x] Fix facts: sampling rates are 44100 and 192000 Hz; the Titanic sank on 15 April 1912

## 2. Teaching quality of each lab

Figure palettes stay as they are.

- [x] Define one lab template: question, figure, real recording, maths, try it, going further ([lab-template.md](lab-template.md))
- [x] State learning goals, prerequisites and estimated time at the top
- [x] One idea per code cell; move setup code into `utils.py`
- [x] Remove functions duplicated in Lab02 and use those in `utils.py`
- [x] Put observatory and transmitter coordinates in one place
- [x] Explain Fourier analysis as "multiply by a test sine and add" before using the FFT
- [x] Add sliders: sampling rate and aliasing, window size in spectrograms
- [x] Add "check your understanding" questions with answers
- [x] Give one worked example before each exploration
- [x] Add alternative text to images
- [x] Lab01
- [x] Lab02
- [x] Lab03 (include a Morse speed and pitch trainer)
- [x] Lab04: finish DCF77, MSF and Beta, with envelope extraction and tests for the decoders
- [x] Lab05: finish Alpha; show hyperbolic lines of position on a map

## 3. Wiki with reliable sources

- [x] Remove or replace the invented citations (4 DOIs do not exist, 2 point to unrelated works)
- [x] Fix dead links
- [x] Remove `verified` entries that no person made; set those pages to `draft`
- [x] Remove tables that describe functions or files that do not exist
- [x] Check every number in the existing pages against its source
- [x] Move agent rules from `.kilo/` to `wiki/AGENTS.md`

## 4. Wiki structure (OKF) and bilingual content

- [ ] Remove frontmatter from subdirectory `index.md` files and from `log.md` (OKF rule)
- [ ] Create the missing Portuguese pages (DCF77, MSF, indexes)
- [ ] Review each translation and record it with `check.py --stamp`
- [ ] Reorganise around observation questions ("What are these lines?", "What time is this signal telling?", "Why does the signal change at sunset?")
- [ ] Define one page template for a pre-university reader
- [ ] Reduce hardware to one page: how a recording is obtained

## 5. PDF book

- [ ] Choose the tool with a two-page prototype (Pandoc or Quarto), in both languages
- [ ] Define chapter order from the `index.md` files
- [ ] Check that equations, footnotes, SVG figures and links between pages survive
- [ ] Add `scripts/build_book.py` producing one PDF per language
- [ ] Add glossary and bibliography

## 6. Automation

- [ ] Run tests and `check.py` in GitHub Actions once the errors are gone
- [ ] Add a pre-commit hook for the fast checks
- [ ] Unit tests for distances, azimuth, spectrograms and decoders
- [ ] Use Ruff only (drop Black and its test)
- [ ] Update the README and publish a Portuguese version
- [ ] Configure and test Binder

## 7. For teachers

- [ ] Teacher notes and solutions for each lab
- [ ] Simple assessment rubric
- [ ] Project ideas for students

## 8. Later, when the core is solid

Ideas kept from the earlier survey.

- [x] Lab06: radio direction finding with crossed loops (Watson-Watt), using the three-channel
      Todmorden recording of 20 February 2012 by the late Paul Nicholson, G8LMD
- [ ] Lab07: solar flares and sudden ionospheric disturbances, with our SuperSID records of
      January–April 2012, GOES X-ray flux and the SID event reports of
      [Lionel Loudet](https://sidstation.loudet.org/data-en.xhtml) (CC BY-NC-SA 3.0)
- [ ] Lab08: natural radio (sferics, tweeks, whistlers)
- [ ] Browser-only version (JupyterLite)
- [ ] Use of public data archives (DIAS, Stanford SID, NOAA GOES)
- [ ] Lab02: loop antenna directivity with the E-W and N-S recordings of 2 February 2011
- [x] Lab06: one loop turned to four positions (Avelinha, 25 February 2011)
- [ ] Capacitor tuning of a loop (13 March 2011)
- [ ] SAQ Grimeton recordings (2010, 2011, 2018, 2019) for a Morse and history activity
- [ ] Quiet 60 kHz recording (Cujó, 27 March 2010) as a clean MSF example
- [x] Leap second of 31 December 2005 in the time signals (DCF77, HBG, MSF), like the
  posts of [Poul-Henning Kamp](https://phk.freebsd.dk/Leap/20051231_HBG/) and
  [PA3FWM](https://pa3fwm.nl/signals/leapsecond-2005/): Lab04 section 7, with two minutes of
  Kamp's recording from Slagelse, given by him to the project
- [x] Leap second of 31 December 2008, also recorded by Kamp in Slagelse (1 million samples per
  second): Lab04 section 7.4, with the whole 61-second minute, HBG right this time and MSF late
  with DUT1
- [x] Loran-C (LF, 100 kHz, switched off in 2015) in Kamp's 2005 recording, as a historical example of
  another hyperbolic system: Lab05 section 5, with the Lessay (6731) and Sylt (7499) chains
- [ ] Analyse [klubnl.pl](https://klubnl.pl/wpr/en/) as a possible source

## 9. Web app (frontend)

A static site in `frontend/`, built like the Wikion frontend (Astro, no backend, the wiki is
only read). Audio is processed in the browser: no file leaves the user's computer.

- [ ] Phase 1, wiki reader: EN/PT pages paired by `x-translation-of`, figures, footnotes and
      sources, search, status badge (draft, verified by whom)
- [ ] Phase 2, spectrogram analyser: open a WAV file (read the header, keep its own sample
      rate, up to 192 kHz), set window, overlap, FFT size and dB range, scrolling waterfall,
      select a time and frequency box, zoom, listen to the selection, export it as WAV or PNG
- [ ] Export the lab palettes (`colormap_vlf_standard`, `colormap_vlf_high_res`) to JSON so
      the app and the notebooks draw the same colours
- [ ] Phase 3, activities: one page per lab with the question, the recording and the
      analyser already set up; later the notebooks themselves in the browser (JupyterLite)
- [ ] Phase 4, online receivers: a list of public VLF streams, each checked by a person
      (operator, place, licence, sample rate, codec), with a live waterfall
- [ ] Recording a stream to WAV in the browser (Web Audio capture), with time and station
      in the file name; scheduled recording needs a small local service, decided later
- [ ] Tests: data contract against the wiki, and the analyser checked against
      `figures/` output for the same file

## Related projects

Worth reading for ideas. These notes come from the earlier survey and were not rechecked.

- jansky (joebarbere): radio astronomy course with a simulated VLF flare chapter
- Stanford SID and SuperSID: school programme for monitoring the ionosphere
- SIDpy (TCDSolar): processing of SID data
- vlfrx-tools: toolkit for natural radio and VLF analysis

See also [vlf-lab-vision.md](vlf-lab-vision.md) and [vlf-resources.md](vlf-resources.md).
