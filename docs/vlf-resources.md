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
| **VLF.it Transmitters** | http://www.vlf.it/transmitter/transmitter.htm | Comprehensive global list with frequencies, locations, callsigns |
| **SAQ Grimeton** | https://alexander.n.se/ | UNESCO heritage transmitter, schedule, history |
| **DCF77 (PTB)** | https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77.html | German time signal, encoding specification |
| **MSF (NPL)** | https://www.npl.co.uk/time-frequency/ | UK time signal, MSF format specification |
| **WWVB (NIST)** | https://www.nist.gov/pml/time-and-frequency-division/radio-station-wwvb | US time signal (60 kHz) |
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
| **AAVSO SID Program** | https://www.aavso.org/solar-section | Global amateur | CSV downloads, API |
| **Stanford SID** | https://sid.stanford.edu/ | Educational focus | School-based monitors |
| **SUPERSID** | https://supersid.org/ | Distributed network | Real-time plots |
| **VLF.it SID** | http://www.vlf.it/sid/sid.htm | European | Monthly reports |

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
**Last Updated**: 2026-12-11  
**Contributions Welcome**: Submit PRs with new resources or corrections