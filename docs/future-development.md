# VLF-LAB: Equivalent Projects & Future Development Ideas

## Overview

This document surveys existing open-source VLF projects, educational resources, and research tools to identify gaps, opportunities, and inspiration for VLF-LAB's future development.

---

## Equivalent Projects Landscape

### 1. Educational VLF Courses & Notebooks

| Project | Description | Key Features | Language | Status |
|---------|-------------|--------------|----------|--------|
| **jansky** (joebarbere) | Hands-on radio astronomy course | 27 chapters, VLF/ionosphere chapter (SuperSID simulation), reproducible with seeded RNG, flat NumPy style | Python/Jupyter | Active, AI-assisted |
| **VLF-LAB** (ricgama) | *This project's origin* | 5 labs, signal analysis, Morse, SAQ, time stations, Alpha | Python/Jupyter | Active (this restructure) |
| **Stanford SID/SuperSID** | Official educational program | Teacher guides, student monitors, centralized data repo | Python (legacy) | Maintained by SARA |

**Key Insights from jansky Chapter 27:**
- Simulates full day of VLF monitoring with diurnal baseline + flare profiles + noise
- Teaches SID detection: running-median detrending + MAD-based thresholding
- Uses flat NumPy (no helper functions) for transparency
- Seeded RNG for reproducibility
- Covers natural VLF: sferics, tweeks, whistlers, chorus

### 2. SID Monitoring Software (Production-Ready)

| Project | Platform | Features | Notable |
|---------|----------|----------|---------|
| **SuperSID** (sberl/ericgibert) | Linux, Windows, RPi | Cross-platform, GUI + text mode, waterfall, NOAA flare overlay, email PDF | Python 3, active |
| **sidmon** (nathan56) | Linux (alsa) | Multi-station, background estimation, transient exclusion, Stanford-format output | Sound card direct |
| **SIDpy** (TCDSolar) | Python package | Process/archive Stanford/SID data, DIAS archive integration, configurable transmitters | pip installable |
| **vlf-sid-monitor** (acrerd) | Windows (RSP2+GNU Radio) | Wideband capture (18-78 kHz), multi-transmitter power logging, live waterfall, Jupyter analysis | SDRplay specific |

**Common Patterns:**
- All use sound card or USB audio for VLF (3-48 kHz fits in audio band)
- Loop antennas (1m typical) for magnetic field pickup
- 1-second integration typical for SID logging
- CSV output with timestamps + transmitter columns
- Running-median detrending for diurnal baseline removal

### 3. Natural Radio & Whistler Analysis

| Project | Focus | Techniques |
|---------|-------|------------|
| **MSc-whistler-waves-detector** (Kojey) | Automatic whistler detection | CNN/YOLO on spectrograms, AWDAnet data (SANAE, Marion), 2300+ labeled events |
| **vlfrx-tools** (TangerineSDR) | Comprehensive VLF toolkit | Whistler/chorus auto-detection, TOGA lightning location, triple-axis bearing, SID detection, noise blanking |
| **WALDO** (waldo.world) | Analysis scripts | Spectrograms, narrowband plots, sound file generation, MapMaker for paths |
| **OnAir** (on-air.dev) | SDR decoder app | Whistler/tweek detection, dispersion search (t = t₀ + D/√f), CSV export |
| **vlf-noise-scout** (altunsumerve) | Dual-channel station | Adaptive noise cancellation (NLMS), live web stream, event-mode waterfall, Blitzortung lightning map |

**Research-Grade Techniques:**
- Dispersion relation: t = t₀ + D/√f (whistlers)
- Tweeks: waveguide ringing ~1.8 kHz ridge
- Chorus: rising/falling tones 0.5-10 kHz
- Sferics: broadband lightning impulses
- AWDAnet: global automatic whistler detection network

### 4. Space Physics & Polarization Analysis

| Project | Focus | Notable |
|---------|-------|---------|
| **pwing_filtering** (david-pisa) | PWING project data | PLHR filter, VLF station attenuation, sferic removal, Stokes polarization, CDF output |
| **hayesla/ionospheric-analysis** | VLF + magnetometer | Solar flare effects on lower ionosphere |
| **JeremyRigney/vlf_data** | Irish receivers (Birr/Dunsink) | DIAS archive access, GOES X-ray overlay, Savitzky-Golay smoothing |

---

## Gap Analysis: What VLF-LAB Has vs. What's Missing

### VLF-LAB Strengths (Current)
✅ Signal analysis fundamentals (sampling, FFT, spectrograms)  
✅ Real audio recordings from actual VLF observations  
✅ Morse code + SAQ Grimeton (UNESCO heritage)  
✅ Geographic calculations (distance, azimuth, great-circle maps)  
✅ Transmitter database with locations  
✅ Bilingual (PT/EN) notebooks  
✅ STEAM-oriented pedagogical framing  

### Missing Compared to Equivalents

| Category | Missing in VLF-LAB | Available in Others |
|----------|-------------------|---------------------|
| **SID Monitoring** | No diurnal simulation, no flare detection algorithm | jansky (simulation), SuperSID/SIDpy (production) |
| **Natural Radio** | Only brief spectrogram examples | vlfrx-tools (auto-detection), MSc-whistler (ML), WALDO (scripts) |
| **Whistler/Tweek/Chorus** | No dedicated analysis | vlfrx-tools, OnAir, Kojey (ML detector) |
| **Polarization** | No Stokes parameters | pwing_filtering (full polarization pipeline) |
| **Real-time/Live** | Static recordings only | vlf-noise-scout (live stream), SuperSID (24/7 logging) |
| **SDR Integration** | Sound card only | vlf-sid-monitor (RSP2), vlfrx-tools, OnAir |
| **Data Archives** | Local media only | DIAS (vlf.ap.dias.ie), Stanford SID archive, WALDO |
| **Automated Decoding** | Manual Morse only | DCF77 decoders (on1arf), Morse ML possible |
| **ML/AI** | None | Kojey (CNN/YOLO whistler), potential for SID classification |
| **Hardware Guides** | None | SuperSID (loop antenna), vlf-noise-scout (dual-channel) |

---

## Future Development Roadmap

### Phase 1: Core Curriculum Completion (Immediate)

#### Lab04: Time Stations - Complete
- [ ] Implement DCF77 amplitude modulation (AM) decoder
- [ ] Implement DCF77 phase modulation (PM/PSK) decoder  
- [ ] Implement MSF (60 kHz) decoder
- [ ] Implement Beta (Russian RJH) decoder
- [ ] Add time synchronization accuracy exercise
- [ ] Leap second handling demonstration

#### Lab05: Alpha Navigation - Complete
- [ ] Implement hyperbolic position fixing (TDOA)
- [ ] Add Omega/LORAN-C comparison
- [ ] Error ellipse computation for position uncertainty
- [ ] Visualize hyperbolic lines of position on map

#### New Lab06: SID Monitoring & Solar Flares
- [ ] Diurnal baseline simulation (from jansky)
- [ ] SID profile modeling (fast rise, slow exponential recovery)
- [ ] Running-median detrending + MAD thresholding detector
- [ ] GOES X-ray flux overlay (NOAA SWPC API)
- [ ] Stanford SID data archive integration (vlf.ap.dias.ie)
- [ ] SuperSID hardware guide (loop antenna, preamp, sound card)

#### New Lab07: Natural Radio Phenomena
- [ ] Sferics/atmospherics characterization
- [ ] Tweeks: waveguide dispersion analysis (~1.8 kHz)
- [ ] Whistlers: dispersion relation fitting (D calculation)
- [ ] Chorus: rising/falling tone detection
- [ ] Hiss: plasmaspheric broadband noise
- [ ] Automated event detection (adapt vlfrx-tools/vtevent)

### Phase 2: Advanced Analysis Capabilities (1-2 months)

#### Signal Processing Enhancements
- [ ] **Wavelet transform** (CWT) for time-frequency analysis alternative
- [ ] **Adaptive filtering** for power line harmonic removal (NLMS from vlf-noise-scout)
- [ ] **Polarization analysis** (Stokes parameters from multi-channel)
- [ ] **Coherence/cross-spectral** analysis for multi-station
- [ ] **Direction finding** (triple-axis: E-field, N-S B, E-W B)

#### Automation & ML
- [ ] **Automatic Morse decoder** (threshold + timing + dictionary)
- [ ] **DCF77/MSF/Beta auto-decoders** (extend on1arf approach)
- [ ] **Whistler detector** (CNN on spectrograms - adapt Kojey)
- [ ] **SID flare classifier** (ML on detrended amplitude profiles)
- [ ] **Transmitter identification** (fingerprinting by frequency stability, modulation)

#### Data Integration
- [ ] **DIAS archive client** (vlf.ap.dias.ie - Birr, Dunsink)
- [ ] **Stanford SID archive** integration
- [ ] **NOAA GOES X-ray** real-time overlay
- [ ] **Blitzortung/WWLLN** lightning correlation
- [ ] **SUPERMAG/INTERMAGNET** geomagnetic indices
- [ ] **WebSDR/KiwiSDR** remote receiver access

### Phase 3: Platform & Community (3-6 months)

#### Interactive & Web
- [ ] **Streamlit/Plotly Dash** web app for live VLF analysis
- [ ] **JupyterLite/WASM** browser-only notebooks (no install)
- [ ] **Google Colab** optimized notebooks with GPU for ML
- [ ] **Binder** deployment with pre-built environment
- [ ] **Mobile-responsive** static HTML export (JupyterBook)

#### Hardware Companion
- [ ] **Loop antenna build guide** (1m square, tuning, preamp)
- [ ] **E-field probe** construction (whip + FET buffer)
- [ ] **Sound card calibration** (frequency response, noise floor)
- [ ] **Raspberry Pi** headless monitoring station (SuperSID port)
- [ ] **RTL-SDR + upconverter** for LF/MF extension

#### Educational Infrastructure
- [ ] **Teacher/instructor guides** per lab
- [ ] **Assessment rubrics** (competency-based)
- [ ] **Student project templates** (science fair, capstone)
- [ ] **Multi-language** (ES, FR, DE via gettext)
- [ ] **Accessibility** (colorblind-safe colormaps, alt text, screen reader)

### Phase 4: Research-Grade Extensions (6-12 months)

#### Citizen Science Platform
- [ ] **Auto-submit SID reports** to Stanford/AAVSO
- [ ] **Collaborative observation logging** (multi-site correlation)
- [ ] **Annual "VLF Sprint"** event for students
- [ ] **Open dataset repository** with DOIs (Zenodo integration)

#### Advanced Physics
- [ ] **Ionospheric tomography** (multi-receiver phase/amplitude)
- [ ] **Waveguide mode fitting** (LWPC/LWPM integration)
- [ ] **Seismo-ionospheric coupling** (earthquake precursor search)
- [ ] **Magnetospheric ULF/ELF** extension (fluxgate magnetometer)

#### ML/AI Research
- [ ] **Foundation model** for VLF spectrograms (self-supervised)
- [ ] **Transfer learning** from audio (AudioSet) to VLF
- [ ] **Few-shot** transmitter classification
- [ ] **Anomaly detection** for unknown signals

---

## Specific Code Contributions to Adopt/Adapt

### From jansky (Chapter 27) - MIT License
```python
# Diurnal baseline simulation
def simulate_vlf_day(hours, flares, diurnal_amp=3.0, noise_sigma=0.3):
    """Generate synthetic day of VLF amplitude with flares."""


# SID profile (fast rise, slow decay)
def sid_profile(t_min, rise_min=5.0, decay_min=40.0):
    """SID amplitude profile: (1-exp(-t/rise))*exp(-t/decay)"""


# Detector: median detrending + MAD threshold
def detect_sids(signal, hours, window_hours=2.0, threshold=5.0):
    """Return detected flare onset hours."""
```

### From vlfrx-tools - BSD License
- `vtevent`: Automatic whistler/chorus detection
- `vtam`: Non-stationary signal magnitude extraction
- `vtpolar`: Triple-axis polar plot movies
- `vtblank`: Impulsive noise blanker (sferics removal)

### From on1arf/sdr-python
- DCF77 PSK decoder using correlation method
- Schmitt trigger for signal conditioning

### From SIDpy (TCDSolar)
- DIAS archive client (vlf.ap.dias.ie)
- Transmitter database management
- Automated plotting pipeline

### From pwing_filtering
- PLHR filter (power line harmonic radiation)
- VLF station attenuation (Alpha, submarine comms)
- Sferic removal (adaptive threshold + Kaiser smoothing)
- Stokes polarization parameters

---

## Competitive Positioning

| Dimension | VLF-LAB | jansky | SuperSID | vlfrx-tools |
|-----------|---------|--------|----------|-------------|
| **Primary Goal** | STEAM Education | Radio Astronomy Course | SID Monitoring | VLF Toolkit |
| **Notebook-First** | ✅ | ✅ | ❌ (scripts) | ❌ (C/Python) |
| **Bilingual** | ✅ PT/EN | ❌ EN only | ❌ EN only | ❌ EN only |
| **Morse/Heritage** | ✅ SAQ, Titanic | ❌ | ❌ | ❌ |
| **Geography/Math** | ✅ Distance, azimuth | ⚠️ Basic | ❌ | ✅ Bearing |
| **SID/Solar** | 🔄 Planned | ✅ Simulated | ✅ Production | ✅ Detection |
| **Natural Radio** | 🔄 Planned | ✅ Overview | ❌ | ✅ Auto-detect |
| **ML/AI Ready** | 🔄 Planned | ❌ | ❌ | ❌ |
| **Hardware Guides** | 🔄 Planned | ⚠️ SuperSID ref | ✅ Detailed | ⚠️ TangerineSDR |

**VLF-LAB's Unique Niche**: *The only bilingual, notebook-first, STEAM-focused VLF educational resource combining signal analysis, heritage radio (SAQ/Morse), geographic visualization, and a clear path from basics to research-grade citizen science.*

---

## Recommended Next Steps (Priority Order)

1. **Week 1-2**: Complete Lab04 & Lab05 content; add SID simulation from jansky
2. **Week 3-4**: Create Lab06 (SID Monitoring) + Lab07 (Natural Radio)
3. **Month 2**: Add DCF77/MSF decoders; DIAS archive client; whistler detector prototype
4. **Month 3**: Streamlit web app; Binder/Colab deployment; hardware guide v1
5. **Month 4-6**: Teacher guides; ML whistler classifier; multi-language; citizen science hooks

---

## Resources to Monitor

| Resource | Type | Update Frequency |
|----------|------|------------------|
| **Stanford SOLAR Center SID** | Educational program | Annual |
| **SARA SuperSID Group** | Community/mailing list | Continuous |
| **vlf.it** | Transmitter database, techniques | Occasional |
| **Natural Radio Lab** | Tutorials, sound gallery | Occasional |
| **WALDO** | Analysis scripts, data format | Occasional |
| **TangerineSDR/vlfrx-tools** | VLF toolkit, SDR integration | Active |
| **jansky** | Radio astronomy course | Active (AI-assisted) |
| **AWDAnet** | Whistler detection network | Research |
| **DIAS VLF Archive** | Irish receiver data | Continuous |
| **NOAA SWPC** | GOES X-ray, space weather | Real-time |

---

*Document Version: 1.0*  
*Last Updated: 2026-12-11*  
*License: CC-BY-SA 4.0*