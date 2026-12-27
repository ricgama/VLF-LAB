# VLF-LAB Roadmap

A visual guide to the science and technology of VLF observation for pre-university teachers
and students. It is built around real observations and signal analysis, explained with
pre-calculus whenever possible. Receiver and amplifier electronics come second.

The wiki converges to a **PDF book**. English is the primary language, Portuguese the
secondary one. Portuguese version: [roadmap-pt.md](roadmap-pt.md).

Tick a box in both files. Progress on the automatic checks:
`uv run python scripts/check.py --execute --online`.

## Next session

In this order:

- [ ] Review Lab06 (EN and PT) with the writing rules, as done for Labs 01 to 05: opening question,
      headings that tell the story, and an ending "What have we learned?" with the limits
- [ ] Wiki: correct the 14 errors that `scripts/check.py` reports and create the missing Portuguese
      pages (section 4)
- [ ] Security: Dependabot alert 99 (Pillow, moderate, `ImageMath`). On 27 December 2026 there was no
      corrected version; check whether we use `ImageMath` and update Pillow when one is released

## 0. Safe ground

- [x] Recover the two Lab05 notebooks (invalid JSON after an agent run)
- [x] Add `scripts/check.py`
- [x] Compare Lab05 with the last commit and restore what was lost (SPF articles and other links)
- [x] Review and commit the pending work (Lab04, Lab05, `utils.py`, `wiki/`)
- [x] Cut the large recordings to short excerpts
- [ ] Publish our original recordings on Zenodo, with a DOI; only excerpts stay in the repository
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
  - [ ] Reduce the SuperSID records to one-minute averages (480 MB in full)
  - [ ] Main day, 10 March 2012: M8.5 flare at 17:45, a clear rise in almost every transmitter
  - [ ] Second day, 4 March 2012: M2.0 flare at 10:52, NAA rises and DHO38 falls; first confirm
        that the fall is not an equipment fault
  - [ ] A day without flares, to show sunrise and sunset
  - [ ] SuperSID records of 10–22 September 2016 (4 transmitters) as extra data for exercises
  - [ ] Extra, eclipse: what the Moon's shadow does to a VLF signal, starting from the
        [2024 eclipse network](https://arxiv.org/abs/2508.04030); look for our own or authorised
        records of 12 August 2026
  - [ ] Extra, gamma-ray burst: the ionosphere as a detector, with
        [GRB 221009A](https://arxiv.org/abs/2210.15284); mention that a
        [2026 reassessment](https://arxiv.org/abs/2605.19608) disputes other effects of this burst
- [ ] Lab08: natural radio (sferics, tweeks, whistlers); needs a source with a clear licence
  - [ ] Tweeks: read the cutoff frequency on the spectrogram and get the height of the ionosphere
        from h = c / 2f (1.8 kHz gives about 83 km), as in this
        [teaching article](https://arxiv.org/abs/2508.16320); needs a night recording
  - [ ] Whistlers: find and compare events in the
        [Heidelberg archive](https://dk7fc.info/events.php?stream=vlf41); ask DK7FC for permission
        to use the audio
- [ ] New lab, ZEVS (82 Hz, below the VLF band): how to send a message with 4-minute symbols, with
      the [spectra recorded in Warsaw](https://klubnl.pl/zevs/) by Jacek Lipkowski, SQ5BPF
      (CC BY 4.0)
  - [ ] Take a short excerpt with one clear message (1.6 GB in full)
  - [ ] Read the symbols on the spectrogram and work out the bit rate (about 0.05 bit/s), following
        the [author's analysis](https://klubnl.pl/wpr/en/2022/06/16/analysis-of-zevs-messages/)
- [ ] Invisible messages (EbNaut): a simulated signal hidden in noise that appears when we add for
      hours, with the [amateur VLF records](https://www.i2phd.org/abelian/abelian.org/vlf/amateur-radio/index.html)
      as context, including the last messages to Todmorden ("BYE" and "TU PAUL", June 2024)
  - [ ] Try to detect the beacon of DL3JMM on 8270.03 Hz (6 W); check first that it is on the air
- [ ] Lab05 note: Alpha at Khabarovsk on F1, reported by DF6NM in December 2026 about 27 dB below
      normal; confirm before using it
- [ ] Search the history of the VLF group on groups.io by hand (whistler, eclipse, unknown signal,
      ZEVS, Alpha) and ask the authors before using a recording; the site requires a licence for
      AI crawlers, so agents must not go through it
- [ ] Browser-only version (JupyterLite)
- [ ] Use of public data archives (DIAS, Stanford SID, NOAA GOES)
- [ ] Lab02: loop antenna directivity with the E-W and N-S recordings of 2 February 2011
- [x] Lab06: one loop turned to four positions (Avelinha, 25 February 2011)
- [ ] Lab06 extra, noise: the same four positions with the electrical panel of the house switched
      on, to see how local noise spoils the directions
- [ ] Capacitor tuning of a loop (13 March 2011): compare the three recordings (0, 3 and 5)
- [ ] Lab03: SAQ Grimeton over the years (2010–2019), a Morse and history activity: why is it
      heard in some years and not in others? Add the reports of 24 December 2026 from the USA
- [ ] Lab03: SAQ warms up. In the full recording of 24 October 2010 its frequency drifts during the
      first minutes, because the transmitter is a rotating machine; measure it and draw the curve
- [ ] Lab03: higher is not better. Compare the noise in the SAQ recordings of Serra da Estrela
      (4 July 2010, 1930 m) and Serra da Arada (24 October 2010, 800 m), with a map of both places
- [ ] Lab03: how the people of Grimeton received the station (the farmers and their cows): find a
      source to cite first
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

### Our own texts

They come after section 4, which defines the page template. Each text is rewritten for the wiki,
in both languages, and needs the agreement of its co-authors first.

- [ ] Ask the co-authors for their agreement
- [ ] 2015 book and Gazeta de Física articles: pages on SAQ and on how to obtain a recording
- [ ] 2010 book (in English): history, from the telegraph to radio
- [ ] ESTGL exercise notebook: questions and exercises for the labs
- [ ] Teacher training course: `wiki/06-education` and section 7

### Bibliography to read and cite

Open each source before citing it. Link to it; do not copy the PDF.

- [ ] Sun and ionosphere (Lab07): Ammar and Ghalila (2016), duration of the disturbances and flare
      class; Clilverd (1999), sunrise effects; Reuveni and Price (2009), 27-day solar rotation;
      Le Minh Tan (2015), SuperSID teaching module
- [ ] Time signals (Lab04): Lombardi (NIST), radio-controlled clocks; Nelson and others, history of
      the leap second
- [ ] History (Lab03): Belrose, on Fessenden and Marconi
- [ ] General reference: Watt, *VLF Radio Engineering* (1967)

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
