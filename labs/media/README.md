# Media files

Portuguese version: [README-pt.md](README-pt.md).

One folder per lab; files used by more than one lab are in `shared/`. Each file is used by both the English and the Portuguese notebooks.

## Naming

Lower case, words separated by `_`, no spaces. Recordings are named `<source>_<yyyymmdd>.wav`, or `<source>_<nn>.wav` when the date is not known.

## Excerpts

Recordings are lossless excerpts (same sample rate and samples) of the originals. The originals are kept by the authors, outside the repository.

One exception: `lab04/leap_second_20051231.wav` and `lab04/leap_second_20081231.wav` come from recordings at 5 million and 1 million samples per second. They are low-pass filtered to 92 kHz and resampled to 200 000 samples per second by [`scripts/make_leap_second_wav.py`](../../scripts/make_leap_second_wav.py). `lab05/loran_c_20060101.wav` comes from the same 2005 recording, low-pass filtered to 120 kHz and resampled to 250 000 samples per second by [`scripts/make_loran_wav.py`](../../scripts/make_loran_wav.py), to keep Loran-C (90–110 kHz).

## Files

| File | Lab | Original | Excerpt | Content |
|---|---|---|---|---|
| `shared/vlf_sample.wav` | 01, 02 | `vlf_sample.wav` | all | Sample of a VLF recording |
| `shared/saq.png` | README | `saq.png` | all | Project banner |
| `lab01/cow.wav` | 01 | `cow.wav` | all | Cow moo |
| `lab01/crickets.wav` | 01 | `crickets.wav` | all | Crickets |
| `lab01/housefly.wav` | 01 | `housefly.wav` | all | Housefly |
| `lab01/dtmf_sequence.wav` | 01 | generated | all | DTMF telephone tones (keys 15924) |
| `lab01/hidden_image.wav` | 01 | generated | all | Word hidden in a spectrogram |
| `lab02/vlf_band_01.wav` | 02 | `obser_001.wav` | 0:00–0:30 | Wide VLF/LF band |
| `lab03/morse_00.wav` | 03 | `MORSE_00.wav` | all | Generated Morse exercise |
| `lab03/morse_01.wav` | 03 | `MORSE_01.wav` | all | Generated Morse exercise |
| `lab03/morse_02.wav` | 03 | `MORSE_02.wav` | all | Generated Morse exercise |
| `lab03/morse_03.wav` | 03 | `MORSE_03.wav` | all | Generated Morse exercise |
| `lab03/morse_04.wav` | 03 | `MORSE_04.wav` | all | Generated Morse exercise |
| `lab03/saq_20101024.wav` | 03 | `SAQ24102010.wav` | 0:30–0:57 | SAQ, 24 October 2010 |
| `lab03/saq_20151024.wav` | 03 | `SAQ24102015.wav` | 0:24–0:39 | SAQ and RDL, 24 October 2015 |
| `lab03/saq_20190630.wav` | 03 | `SAQ30062019.wav` | 1:09–2:01 | SAQ, 30 June 2019 |
| `lab03/rdl_20100630.wav` | 03 | `RDL30062010.wav` | 2:00–2:51 | RDL, 30 June 2010 |
| `lab03/rdl_20110630.wav` | 03 | `RDL.wav` | 1:58–2:58 | RDL, FSK Morse on 21.1 kHz, 30 June 2011 |
| `lab04/timesignals_20110202.wav` | 04 | `logfile1_02_02_2011.wav` | 2:23–4:28 | MSF, DCF77 and Beta, 2 February 2011 |
| `lab04/msf_20170505.wav` | 04 | `Avelinha-5-5-2017-I.wav` | 0:00–1:41 | MSF and DCF77, Avelinha, 5 May 2017 |
| `lab04/rjh69_20170828.wav` | 04 | `RJH6928082017_sample_I.wav` | 0:30–1:30 | RJH69 (Beta), 28 August 2017 |
| `lab04/beta_20170828_morse.wav` | 04 | `28_08_2017_Avelinha.WAV` | 9:58–10:05 | RJH69 Morse identification, 25 kHz |
| `lab04/beta_20170828_time.wav` | 04 | `28_08_2017_Avelinha.WAV` | 17:08–17:13 | Beta time pulses, 25 kHz |
| `lab04/beta_20170828_schedule.npz` | 04 | `28_08_2017_Avelinha.WAV` | all (53 min), 2 s averages | Reduced data, 16–28 kHz |
| `lab04/leap_second_20051231.wav` | 04 | `f0000474.dz2`, `f0000475.dz2` | all, 0–92 kHz at 200 kHz (see above) | MSF, HBG and DCF77 during the leap second, 23:59:09–00:01:08 UTC |
| `lab04/leap_second_20081231.wav` | 04 | `f0000140.dz2` | 1:54–3:27, 0–92 kHz at 200 kHz (see above) | MSF, HBG and DCF77 during the leap second, 23:58:58–00:00:31 UTC |
| `lab05/alpha_20110202.wav` | 05 | `g6.wav` | 0:00–1:00 | Alpha band, 2 February 2011 |
| `lab05/loran_c_20060101.wav` | 05 | `f0000475.dz2` | 0:00–0:30, 0–120 kHz at 250 kHz (see above) | Loran-C chains 6731 and 7499, 00:00:09–00:00:39 UTC, 1 January 2006 |
| `lab06/rdf_todmorden_20120220.wav` | 06 | `rdf_Todmorden.wav` | 0:00–0:10 | Three channels (loop 82°, loop 10°, vertical E-field), 20 February 2012 12:30 UT |


The figures that use these files are built by the scripts in [`figures/`](../../figures/).

## Origin, station and licence

| Files | Station | Date | Where | Receiver | Licence |
|---|---|---|---|---|---|
| `lab04/timesignals_20110202.wav` | MSF, DCF77 | 2 February 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal | loop antenna and sound card | CC BY-SA 4.0 |
| `lab04/msf_20170505.wav` | MSF, DCF77 | 5 May 2017 | Avelinha, Portugal | loop antenna and sound card | CC BY-SA 4.0 |
| `lab04/beta_20170828_*`, `lab04/rjh69_20170828.wav` | RJH69 and other Beta stations | 28 August 2017 | Avelinha, Portugal | loop antenna and sound card | CC BY-SA 4.0 |
| `lab04/leap_second_20051231.wav`, `lab04/leap_second_20081231.wav`, `lab05/loran_c_20060101.wav` | MSF, HBG, DCF77, Loran-C | 31 December 2005 – 1 January 2006, 31 December 2008 – 1 January 2009 | Slagelse, Denmark | Poul-Henning Kamp's receiver: loop antenna and low-pass filter, 5 million (2005) or 1 million (2008) samples per second, rubidium time base | Recorded by Poul-Henning Kamp and given by him to VLF-LAB in 2026, with "any right to the files that is mine to give"; not covered by the repository licence |
| `lab03/rdl_20110630.wav` | RDL | 30 June 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal | loop antenna and sound card | CC BY-SA 4.0 |
| `lab05/alpha_20110202.wav` | Alpha (RSDN-20) | 2 February 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal (antenna east–west) | loop antenna and sound card | CC BY-SA 4.0 |
| `lab06/rdf_todmorden_20120220.wav` | VLF band, 3–96 kHz | 20 February 2012 | Todmorden (Lumbutts), England, 53.703° N 2.072° W | Paul Nicholson's receiver: two 20 m² loops and a vertical E-field antenna, 192 kHz ([Todmorden VLF](https://klubnl.pl/abelian.org/todmorden-vlf.html)) | Recorded by the late Paul Nicholson, G8LMD, and given by him to VLF-LAB in 2012 for teaching; not covered by the repository licence |
| `lab02/vlf_band_01.wav`, `shared/vlf_sample.wav` | VLF band | not recorded | Portugal | loop antenna and sound card | CC BY-SA 4.0 |
| `lab03/saq_*`, `lab03/rdl_20100630.wav` | SAQ (Grimeton), RDL | see file name | Portugal | loop antenna and sound card | CC BY-SA 4.0 |
| `lab03/morse_*.wav` | generated | not applicable | not applicable | not applicable | CC BY-SA 4.0 |
| `lab01/dtmf_sequence.wav`, `lab01/hidden_image.wav` | generated by `scripts/make_lab01_sounds.py` | not applicable | not applicable | not applicable | CC BY-SA 4.0 |
| `lab01/cow.wav`, `lab01/crickets.wav`, `lab01/housefly.wav`, `shared/saq.png` | not applicable | unknown | unknown | unknown | **to be confirmed** |

## Images from other authors

| File | Content | Author | Source | Licence |
|---|---|---|---|---|
| `lab06/goniometer_s25.jpg` | Royal Navy radiogoniometer S 25 | HM Signal School, Portsmouth | [Commons](https://commons.wikimedia.org/wiki/File:Radiogoniometer_RN_S25_internal_workings.jpg) | Public domain |
| `lab06/df_truck_1927.jpg` | British Post Office direction finding truck, 1927 | Radio News, July 1927 | [Commons](https://commons.wikimedia.org/wiki/File:British_Post_Office_interference_finding_truck_1927.jpg) | Public domain |
| `lab06/huffduff_antenna_1951.png` | Huff-duff antenna, frigate Shamsher, 1951 | Allan C. Green; detail by Althiphika | [Commons](https://commons.wikimedia.org/wiki/File:Shamsher_Pakistan_SLV_Green_1951_detail.png) | Public domain |
| `lab06/huffduff_hms_belfast.jpg` | Huff-duff receiver, HMS Belfast | Rémi Kaupp, 2007 | [Commons](https://commons.wikimedia.org/wiki/File:HMS_Belfast_-_Huff_Duff.jpg) | CC BY-SA 3.0 |
