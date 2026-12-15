# VLF-LAB: Information Sources & References

## Primary VLF Resources & Communities

### Natural Radio Lab
- **URL**: https://naturalradiolab.com/
- **Description**: Comprehensive resource for natural VLF radio phenomena (whistlers, tweeks, chorus, sferics). Excellent tutorials on receiver building, signal identification, and spectrogram interpretation.
- **Key Sections**: Receiver designs, sound gallery, spectrogram guide, observation techniques
- **License**: Educational/Amateur use

### VLF.it (Italian VLF Community)
- **URL**: http://www.vlf.it/
- **Description**: Historic and authoritative VLF resource by Renato Romero (IK1QFK). Covers transmitters, receivers, natural phenomena, and experimental techniques.
- **Key Sections**: 
  - Transmitter database (Alpha, Beta, SAQ, military, time signals)
  - Receiver projects (loop antennas, E-field probes)
  - Natural radio phenomena atlas
  - SAQ Grimeton coverage
  - Software tools (Spectrum Lab configs)

### British Astronomical Association - Radio Astronomy Section
- **URL**: https://britastro.org/section_information_/radio-astronomy-section-overview/radio-astronomy-basics/vlf
- **Description**: Professional/amateur astronomy perspective on VLF. Focus on solar-terrestrial physics, SID monitoring, and geomagnetic effects.
- **Key Sections**: VLF basics, SID monitoring guide, receiver recommendations, data submission

### Stanford VLF Research Group (Koç University)
- **URL**: https://vlfstanford.ku.edu.tr/research_topic_inlin/introduction-vlf/
- **Description**: Academic research perspective on VLF wave-particle interactions, lightning effects on radiation belts, and ionospheric remote sensing.
- **Key Sections**: Research publications, VLF theory, instrumentation, data analysis methods

---

## Transmitter Databases & References

### VLF/LF Transmitter Lists
| Resource | URL | Coverage |
|----------|-----|----------|
| **VLF.it frequency guide** | http://www.vlf.it/trond2/list.html | ELF and VLF frequency guide by Trond Jacobsen |
| **SAQ Grimeton** | https://alexander.n.se/ | UNESCO heritage transmitter, schedule, history |
| **DCF77 (PTB)** | https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77.html | German time signal, encoding specification |
| **MSF (NPL)** | https://www.npl.co.uk/time-frequency/ | UK time signal, MSF format specification |
| **WWVB (NIST)** | https://www.nist.gov/pml/time-and-frequency-division/time-distribution/radio-station-wwvb | US time signal (60 kHz) |
| **Beta (Russian)** | http://www.vlf.it/russianvlf/russianvlf.htm | Russian time/navigation system RJH63/69/77/86/90 |
| **Alpha (Russian)** | http://www.vlf.it/alphatrond/alpha.htm | Russian hyperbolic navigation system |

### Military & Government VLF
| Station | Frequency | Location | Purpose |
|---------|-----------|----------|---------|
| **NAA** | 24.0 kHz | Cutler, Maine, USA | US Navy submarine comms |
| **NML** | 25.2 kHz | LaMoure, ND, USA | US Navy |
| **DHO38** | 23.4 kHz | Rhauderfehn, Germany | German Navy |
| **HWU** | 21.75 kHz | Rosnay, France | French Navy |
| **GBZ** | 19.6 kHz | Anthorn, UK | Royal Navy |
| **JXN** | 16.4 kHz | Noviken, Norway | NATO/Norwegian |
| **TBB** | 26.7 kHz | Istanbul, Turkey | Turkish Navy |
| **RDL** | 18.1/21.1 kHz | Russia | Russian Navy + Morse |

---

## Natural VLF Phenomena References

### Phenomenon Classification
| Phenomenon | Frequency Range | Duration | Origin | Key References |
|------------|-----------------|----------|--------|----------------|
| **Sferics/Atmospherics** | Broadband < 30 kHz | < 1 ms | Lightning | Helliwell (1965), *Whistlers and Related Ionospheric Phenomena* |
| **Tweeks** | 1-10 kHz | 10-100 ms | Lightning + waveguide dispersion | VLF.it tweek gallery |
| **Whistlers** | 1-30 kHz | 0.1-10 s | Lightning + magnetospheric ducting | Helliwell, Stanford VLF group |
| **Chorus** | 0.5-10 kHz | 0.1-1 s (elements) | Magnetospheric cyclotron resonance | Santolík et al. (2003) |
| **Hiss** | 0.5-5 kHz | Continuous | Plasmaspheric turbulence | Meredith et al. (2007) |
| **SIDs** | VLF carrier amplitude/phase | Minutes-hours | Solar X-ray flare ionization | AAVSO SID program |
| **Gamma-ray Burst Effects** | VLF perturbations | Seconds-minutes | GRB ionization | Inan et al. |

### Key Academic References
1. **Helliwell, R.A.** (1965). *Whistlers and Related Ionospheric Phenomena*. Stanford University Press. — *The classic text*
2. **Inan, U.S. & Inan, A.S.** (2010). *Electromagnetic Waves in the Ionosphere*. Cambridge University Press.
3. **Rycroft, M.J. et al.** (2000). *Coupling of the Earth's Atmosphere with the Ionosphere and Magnetosphere*. Springer.
4. **Dowden, R.L.** (1997). *The Physics of the Ionosphere*. Chapman & Hall.

---

## Software Tools & Analysis Platforms

### Spectrogram & Signal Analysis
| Tool | Platform | License | Best For |
|------|----------|---------|----------|
| **Spectrum Lab** | Windows (Wine/Linux) | Free | Real-time spectrograms, VLF monitoring, conditional actions |
| **ARGO** | Windows | Free | Weak signal detection, QRSS, spectrogram recording |
| **Hoka Code300-32** | Windows | Commercial | Professional decoder (Morse, RTTY, NAVTEX, etc.) |
| **SPEAR** | Windows | Free | Spectrogram analysis, annotation |
| **Sonic Visualiser** | Cross-platform | GPL | Audio/spectrogram annotation, VAMP plugins |
| **Audacity** | Cross-platform | GPL | Basic recording, FFT, spectrogram view |
| **Baudline** | Linux/Mac/Win | Free (non-commercial) | Advanced signal analysis, scientific visualization |

### Python Ecosystem (Used in VLF-LAB)
| Package | Purpose | VLF Application |
|---------|---------|-----------------|
| **NumPy/SciPy** | Numerical computing, FFT | Core signal processing |
| **Matplotlib** | Plotting | Waveforms, spectrograms, maps |
| **Cartopy** | Geographic projections | Transmitter mapping, great circles |
| **SoundFile** | Audio I/O | WAV/FLAC reading |
| **LibROSA** | Audio analysis | Spectrograms, MFCC, onset detection |
| **Obspy** | Seismology toolbox | Spectrograms, filtering, array processing |
| **Sunpy** | Solar physics | Solar flare data, GOES X-ray flux |

### SDR & Real-Time Processing
| Platform | Hardware Support | VLF Relevance |
|----------|------------------|---------------|
| **GNU Radio** | RTL-SDR, HackRF, USRP, Airspy | Full SDR chains, custom demodulators |
| **RTL-SDR** | RTL2832U dongles (with upconverter) | Low-cost LF/MF/HF reception |
| **Red Pitaya** | FPGA-based SDR lab | Standalone VLF receiver, web interface |
| **KiwiSDR** | BeagleBone + cape | Networked SDR, TDoA positioning |
| **WebSDR** | Browser-based | Remote receiver access worldwide |

---

## Citizen Science & Data Networks

### SID Monitoring Networks
| Network | URL | Coverage | Data Access |
|---------|-----|----------|-------------|
| **Stanford SID** | https://sid.stanford.edu/ | Educational focus | School-based monitors |
| **SUPERSID** | https://supersid.org/ | Distributed network | Real-time plots |

### Lightning Detection Networks
| Network | Method | Coverage | Data |
|---------|--------|----------|------|
| **WWLLN** | VLF TDoA | Global | Research access |
| **GLD360** | VLF/LF TDoA | Global | Commercial |
| **ENTLN** | VLF/LF | Americas | Commercial |
| **Blitzortung** | VLF TDoA (amateur) | Europe/Global | Open data |
| **EUCLID** | Operational meteorological | Europe | EUMETNET members |

### Geomagnetic & Space Weather
| Resource | Data | Access |
|----------|------|--------|
| **INTERMAGNET** | 1-sec geomagnetic data | Open, standardized |
| **SUPERMAG** | Global magnetometer indices | Open |
| **NOAA SWPC** | GOES X-ray, Kp, Dst, solar wind | Open API |
| **GFZ Potsdam** | Kp, ap, Dst indices | Open |
| **OMNIWeb** | Solar wind + IMF + indices | NASA/GSFC |

---

## Educational & Tutorial Resources

### Receiver Building Guides
| Resource | Type | Level |
|----------|------|-------|
| **Natural Radio Lab - Receivers** | Loop/E-field designs | Beginner-Advanced |
| **VLF.it - Ricevitori** | Schematics, PCB layouts | Intermediate |
| **AAVSO SID Monitor** | Preamp + sound card | Beginner |
| **INSPIRE Project** | Educational VLF receiver | Student/Teacher |
| **Radio JOVE (NASA)** | 20 MHz kit (Jupiter/Io) | Education |

### Online Courses & Lectures
| Platform | Course | Link |
|----------|--------|------|
| **MIT OpenCourseWare** | 6.013 Electromagnetics | https://ocw.mit.edu |
| **Coursera** | Digital Signal Processing | Multiple offerings |
| **YouTube - w2aew** | Spectrum analyzer tutorials | https://youtube.com/w2aew |
| **YouTube - SignalsEverywhere** | SDR, RF basics | https://youtube.com/SignalsEverywhere |
| **ARRL** | Radio fundamentals | https://arrl.org |

### Books (Accessible to Advanced Students)
1. **Ian Poole** - *Radio Wave Propagation for Radio Amateurs* (RSGB)
2. **ARRL** - *The ARRL Handbook* (annual, comprehensive reference)
3. **Ian Hickman** - *Practical RF Handbook* (Newnes)
4. **Chris Priestley** - *VLF Radio Engineering* (Pergamon, 1972 - classic)
5. **Davies, K.** - *Ionospheric Radio* (IEE, 1990)

---

## Historical & Cultural Context

### Key Historical Transmitters
| Station | Year | Significance |
|---------|------|--------------|
| **SAQ Grimeton** | 1924 | Only working Alexanderson alternator, UNESCO |
| **RCA Rocky Point** | 1920s | First transatlantic commercial VLF |
| **NSS Annapolis** | 1918 | First US Navy VLF, "The Voice of the Navy" |
| **GBR Rugby** | 1926 | British Empire wireless chain |
| **Norddeich Radio** | 1907 | First German coastal station |

### Heritage Preservation
- **Alexander Association** (SAQ): https://alexander.n.se/
- **VLF Heritage**: Documentation of decommissioned stations
- **Marconi Calling**: https://www.marconicalling.com/

---

## Research Papers (Open Access Selection)

### VLF Propagation & Ionosphere
- Thomson, N.R. et al. (2007). "VLF propagation across the terminator." *Radio Science*.
- McRae, W.M. & Thomson, N.R. (2004). "Solar flare effects on VLF propagation." *J. Atmos. Solar-Terr. Phys.*
- Rodger, C.J. et al. (2015). "VLF remote sensing of the lower ionosphere." *Space Science Reviews*.

### Lightning & Whistlers
- Cummer, S.A. & Inan, U.S. (2000). "Modeling ELF/VLF propagation." *Radio Science*.
- Füllekrug, M. et al. (2006). "Lightning detection with VLF radio." *Surveys in Geophysics*.

### Space Weather & Radiation Belts
- Clilverd, M.A. et al. (2006). "Energetic electron precipitation." *J. Geophys. Res.*
- Rodger, C.J. et al. (2008). "Subionospheric VLF monitoring." *Space Weather*.

---

## Sources Opened and Checked for VLF-LAB

Every entry below was opened while writing the labs and the wiki. The other sections of this
file are an older, unchecked list.

### Papers and reports
| Source | What we use it for |
|--------|--------------------|
| N. R. Thomson, M. A. Clilverd, C. J. Rodger, "Ionospheric D Region: Characteristics Near Dawn and Dusk", *JGR Space Physics* 130 (2025), e2024JA033610, https://doi.org/10.1029/2024JA033610 | D region near 70 km by day and 85 km by night; dawn and dusk behaviour |
| N. R. Thomson, M. A. Clilverd, W. M. McRae, "Nighttime ionospheric D-region parameters from VLF phase and amplitude", *JGR* 112 (2007), A07304, https://doi.org/10.1029/2007JA012271 | Night D region: 85.1 km, 0.63 /km |
| C. E. Shannon, "Communication in the Presence of Noise", *Proc. IRE* 37 (1949), https://doi.org/10.1109/JRPROC.1949.232969 | Sampling theorem (Theorem 1) |
| S. W. Smith, *The Scientist and Engineer's Guide to DSP*, ch. 3.2 and 9.1, https://www.dspguide.com/ch3/2.htm | Aliasing, spectral analysis |
| BIPM, Annual Report on Time Activities, "Time signals", 2025, https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf | DCF77, MSF, WWVB, JJY, BPC, Beta stations |
| ITU-R M.1677-1, "International Morse code", https://www.itu.int/rec/R-REC-M.1677-1-200910-I/ | Morse timing: dash = 3 dots, gaps of 1, 3 and 7 dots |
| W. Gu et al., "Alpha Transmitter Signal Reflection and Triggered Emissions", *GRL* 47 (2020), https://doi.org/10.1029/2020GL090165 | Alpha transmitters (Lab05) |
| A. Aibéo, N. André, R. Gama, "Construção de recetores rádio como introdução à Física das Telecomunicações", parts I and II, *Gazeta de Física* 37(1) and 37(2), SPF, https://www.spf.pt/magazines/GFIS/113/913 and https://www.spf.pt/magazines/GFIS/114/931 | Our receivers, military transmitters heard in Portugal |
| W. E. Mazur, Jr., "Operational considerations for the use of Loran-C skywaves for time synchronization", NASA TM X-65515, Goddard Space Flight Center, April 1971, https://ntrs.nasa.gov/api/citations/19710015404/downloads/19710015404.pdf | Loran-C at 100 kHz: eight pulses 1 ms apart, master ninth pulse 2 ms later, emission delay, ground wave and sky wave delays by night and day (Lab05 section 5) |

### Community sources
| Source | What we use it for |
|--------|--------------------|
| IK1QFK, "Station setup and receiving techniques 1", vlf.it, http://www.vlf.it/receptiontec1/receptiontec1.htm | Receiving station setup |
| C. Parmigiani IZ2FER, "VLF@home", vlf.it, http://www.vlf.it/vlfathome/vlfathome.htm | Recording at home |
| T. Jacobsen, "The Russian VLF Navaid System, Alpha, RSDN-20", vlf.it, http://www.vlf.it/alphatrond/alpha.htm | Alpha pattern and frequencies |
| T. Jacobsen, "The Russian VLF time-signal stations, Beta", vlf.it, http://www.vlf.it/russianvlf/russianvlf.htm | Beta stations |
| P.-H. Kamp, "2005-12-31 Leapsecond mistake by HBG", revision of 7 January 2006, https://phk.freebsd.dk/Leap/20051231_HBG/ | HBG inserting the leap second after its triple hour marker (Lab04 section 7) |
| P.-H. Kamp, email to R. Gama, December 2026 (personal communication) | Recordings of the 2005 and 2008 leap seconds in Slagelse, Denmark: receiver, sample rate, time base, and permission to use them (Lab04 section 7, Lab05 section 5) |
| P. Nicholson, emails to R. Gama on radio direction finding, 16 February 2012 (personal communication) | Watson-Watt formula, Poynting vector method, Tsuruda–Hayashi NPE method, polarisation and multipath errors (Lab06) |
| W. Büscher DL4YHF, "VLF loop antennas for Radio Direction Finding", https://www.qsl.net/dl4yhf/vlf_rdf/vlf_rdf_loop.html | Crossed ferrite loops, 180° ambiguity, alignment with DHO38 (Lab06) |
| DL4YHF, "Colour Direction Finder (in Spectrum Lab)", https://www.qsl.net/dl4yhf/speclab/colourdf.htm | Crossed loops plus E-field antenna, calibration against known transmitters (Lab06) |
| R. Romero IK1QFK, "RDF software using a fixed loop", vlf.it, http://www.vlf.it/rdfsoftware/rdf.html (read from a 2012 copy; the server did not answer on 2026-12-14) | Two fixed orthogonal loops and a sound card (Lab06) |
| Wikipedia, "Direction finding", https://en.wikipedia.org/wiki/Direction_finding | Loop nulls, sense antenna, Watson-Watt and lightning location (Lab06) |
| A. O. Bauer, "HF/DF An Allied Weapon against German U-Boats 1939-1945", 2004, http://jproc.ca/rrp/hfdf1998.pdf | History: Bellini-Tosi goniometer (1907), Watson-Watt and Herd twin-channel receiver for thunderstorms (1926), shipborne HF/DF and its calibration (Lab06) |
| P. Nicholson, "Some notes on the averaging of bearings", abelian.org/vlf/bearings.html (copy of 14 February 2012) | Averaging bearings with direction cosines; Mitsuta method; Yamartino standard deviation (Lab06) |
| P. Nicholson, "Todmorden VLF", mirror of abelian.org kept by klubnl.pl, https://klubnl.pl/abelian.org/todmorden-vlf.html | The Todmorden receiver (2005 to June 2024): 20 m² loops, vertical E-field antenna, 192 kHz, GPS timing, calibration (Lab06) |
| klubnl.pl, https://klubnl.pl/wpr/en/ | To analyse: possible further source; keeps the abelian.org mirror |
| J. Rizzo KC3EEY, "Remembering and Honoring Paul Nicholson G8LMD", HamSCI Workshop 2026, https://hamsci.org/sites/default/files/article/Workshop_2026/Remembering%20and%20Honoring%20Paul%20Nicholson%20G8LMD%20Passionate%20VLF%20Enthusiast%20and%20Master%20HamSCI%202026%20Jonathan%20Rizzo%20KC3EEY%204.pdf | Paul Nicholson's VLF work (Todmorden receiver, vlfrx-tools, abelian.org) |
| PA3FWM, "Longwave radio signals during a leap second", https://pa3fwm.nl/signals/leapsecond-2005/ | HBG's triple pulse at 23:59:60, MSF DUT1 sent as +0.4 s instead of +0.3 s (Lab04 section 7) |
| PA3FWM (P.-T. de Boer), "LORAN-C shutdown, December 2015", 2016, https://pa3fwm.nl/signals/loran-2015 | The Lessay chain (6731) received in the Netherlands as it was switched off, time differences from the arrival of the pulses (Lab05 section 5) |
| Wikipedia, "Loran-C", https://en.wikipedia.org/wiki/Loran-C | 90–110 kHz, European chains switched off at the end of 2015, experimental Rugby transmitter in chain 6731 until July 2007 (Lab05 section 5) |
| European Loran-C Website, pages "Loran-C definitions", "GRI 6731" and "GRI 7499", copy of 25 November 2014 in the Internet Archive, https://web.archive.org/web/20141125170733/http://www.loran-europe.eu/viewpage.php?page_id=10 | Station coordinates, emission delays and powers of the Lessay and Sylt chains, master and secondary pulses (Lab05 section 5) |

### Data
| Source | Licence | What we use it for |
|--------|---------|--------------------|
| L. Loudet, SID monitoring station (AAVSO observer A118), https://sidstation.loudet.org/data-en.xhtml | CC BY-NC-SA 3.0 Unported, as stated on the site | Monthly AAVSO SID event reports (`A118<station>.dat`, 2006 onwards) to compare with our own SID records (Lab07). The site was unreachable on 2026-12-14; the files are kept in the Internet Archive (https://web.archive.org/). The NC term is not compatible with CC BY-SA 4.0, so these files stay in their own folder under their own licence. |
| P. Nicholson (G8LMD, †), three-channel VLF recording, Todmorden (UK), 2012-02-20 12:30 UT, 192 kHz: E/W loop (effective azimuth 82°), N/S loop (10°), vertical E-field | Given to VLF-LAB by the author, 2012 | Radio direction finding with the Watson-Watt method (Lab06) |
| NOAA SWPC, GOES-15 X-ray flux, 2012 | US government data, public domain | Solar flares compared with SID records (Lab07) |

---

## Data Repositories & Archives

| Repository | Data Type | Access |
|------------|-----------|--------|
| **Zenodo** | VLF datasets, software | DOI, open |
| **Figshare** | Spectrogram collections | DOI, open |
| **NASA CDAWeb** | Space physics data | Open |
| **ESA PSDB** | Cluster, Swarm, etc. | Registered |
| **INTERMAGNET** | Geomagnetic 1-sec | Open |
| **WDC Geomagnetism** | Indices, observatory data | Open |

---

## Conferences & Meetings

| Event | Frequency | Focus |
|-------|-----------|-------|
| **URSI GASS** | Triennial | Radio science union |
| **AGU Fall Meeting** | Annual | Space physics, ionosphere |
| **EGU General Assembly** | Annual | Geosciences, ionosphere |
| **VLF/ELF Workshop** | Biennial | Specialized VLF community |
| **HamSCI Workshop** | Annual | Ham radio science citizen science |

---

## License & Attribution

This resource compilation is provided for **educational purposes** under **CC-BY-SA 4.0**. 

When using specific data, software, or content from the listed sources, please respect their individual licenses and attribution requirements.

**Maintained by**: VLF-LAB Project  
**Last Updated**: 2026-12-14  
**Contributions Welcome**: Submit PRs with new resources or corrections