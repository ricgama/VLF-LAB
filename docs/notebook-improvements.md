# VLF-LAB: Notebook Improvement Suggestions

## Overview

This document analyzes the current VLF-LAB notebooks (5 labs in PT/EN) and provides structured improvement suggestions across technical, pedagogical, and usability dimensions.

---

## Current State Summary

| Lab | Title | Cells | Status | Language Coverage |
|-----|-------|-------|--------|-------------------|
| 01 | Signal Analysis | 126 | Complete | PT, EN |
| 02 | VLF Introduction | 70/73 | Complete | PT, EN |
| 03 | Morse & SAQ | 93/100 | Complete | PT, EN |
| 04 | Time Stations | 52/57 | **In Development** | PT, EN |
| 05 | Alpha Navigation | 18/21 | **In Development** | PT, EN |

---

## Technical Improvements

### 1. Code Quality & Consistency

#### Issue: Mixed Parameter Naming Conventions
- **Current**: Notebooks use `x_label`, `y_label`, `fig_size` but utils.py uses `xlabel`, `ylabel`, `figsize`
- **Fix**: ✅ Already addressed in recent update
- **Recommendation**: Add automated linting to catch mismatches

#### Issue: Hard-coded Values
- **Examples**: `Viseu = (40.6582338,-7.9123233)` repeated across notebooks
- **Recommendation**: 
  - Create a `config.py` or `locations.py` with common observatory coordinates
  - Use environment variables for user location
  - Example:
  ```python
  # labs/config.py
  OBSERVATORIES = {
      "viseu": (40.6582338, -7.9123233),
      "porto": (41.1579, -8.6291),
      "lisbon": (38.7223, -9.1393),
  }
  TRANSMITTERS = {...}
  ```

#### Issue: Duplicate Function Definitions in Notebooks
- **Lab02**: Defines `Distancia()` and `Azimute()` inline (lines 332-368) which duplicate `utils.py`
- **Recommendation**: Remove inline definitions, import from utils

#### Issue: Inconsistent Sampling Rate Handling
- **Lab01**: Uses 44100, 100, 200, 1024, 8, 6, 4410 interchangeably without clear rationale
- **Recommendation**: Add a "Sampling Rate Best Practices" sidebar cell explaining choices

### 2. Error Handling & Robustness

#### Missing: Input Validation
- **Problem**: No validation for audio file existence, sample rate compatibility, array dimensions
- **Recommendation**: Add try/except blocks with user-friendly messages
```python
def safe_read_audio(filepath, expected_sr=None):
    try:
        data, sr = sf.read(filepath)
        if expected_sr and sr != expected_sr:
            warnings.warn(f"Sample rate mismatch: {sr} != {expected_sr}")
        return data, sr
    except FileNotFoundError:
        raise FileNotFoundError(f"Audio file not found: {filepath}. Run download script first.")
    except Exception as e:
        raise RuntimeError(f"Error reading {filepath}: {e}")
```

#### Missing: Graceful Degradation for Missing Media
- **Problem**: Notebooks crash if media files missing
- **Recommendation**: 
  - Add media file manifest/checksums
  - Provide download script (`scripts/download_media.py`)
  - Show placeholder with instructions if file missing

### 3. Performance Optimization

#### Issue: Recomputing Same Values
- **Example**: `time_array = np.arange(...)` computed multiple times per notebook
- **Recommendation**: Cache in variables, use `%%time` magic for profiling

#### Issue: Large Audio Files Loaded Entirely
- **Files**: `MSF26032010.wav` (46 MB), `obser_001.wav` (45 MB), `SAQ30062019.wav` (46 MB)
- **Recommendation**: 
  - Add `dtype='float32'` to reduce memory
  - Implement chunked processing for long recordings
  - Provide downsampled versions for quick exploration

---

## Pedagogical Improvements

### 1. Learning Objectives & Structure

#### Missing: Explicit Learning Objectives
- **Current**: No clear learning goals stated at notebook start
- **Recommendation**: Add "Learning Objectives" section after index:
```markdown
## Learning Objectives
By the end of this lab, you will be able to:
- [ ] Explain the Nyquist-Shannon sampling theorem
- [ ] Compute and interpret FFT of a signal
- [ ] Create and read spectrograms
- [ ] Identify time-frequency resolution trade-offs
```

#### Missing: Prerequisites & Difficulty Rating
- **Recommendation**: Add metadata cell at top:
```markdown
**Prerequisites**: Basic Python, NumPy basics, High-school trigonometry
**Estimated Time**: 2-3 hours
**Difficulty**: ⭐⭐ (Beginner-Intermediate)
**Required Files**: `vlf_sample.wav`, `cow.wav`, `crickets.wav`, `equation9sec.wav`
```

### 2. Interactive Elements

#### Underutilized: ipywidgets
- **Current**: Only Lab01 uses `interactive()` for sine wave explorer
- **Opportunities**:
  - **Lab01**: Interactive sampling rate explorer (show aliasing in real-time)
  - **Lab02**: Interactive map with transmitter checkboxes
  - **Lab03**: Morse code speed/pitch trainer widget
  - **Lab04**: Time signal decoder with adjustable parameters
  - **All**: Parameter sliders for spectrogram (NFFT, overlap, colormap)

#### Missing: Formative Assessment
- **Recommendation**: Add "Check Your Understanding" cells:
```markdown
### 🤔 Check Your Understanding
**Q**: If you sample a 5 kHz signal at 8 kHz, what frequency will you observe?
- A) 5 kHz
- B) 3 kHz ← Correct (aliasing: 8-5=3)
- C) 8 kHz

*Click to reveal answer*
```

### 3. Scaffolding & Progression

#### Issue: Large Jumps in Complexity
- **Lab01→Lab02**: Goes from basic FFT to geographic calculations + Cartopy maps
- **Recommendation**: Insert "Bridge" mini-activities:
  - Coordinate system primer (lat/lon → cartesian)
  - Map projection basics

#### Missing: Worked Examples Before Exercises
- **Current**: Exercises (Explorações) have minimal guidance
- **Recommendation**: Provide 1 fully worked example per exercise type

---

## Usability & UX Improvements

### 1. Navigation & Cross-referencing

#### Issue: Broken Anchor Links
- **Current**: Markdown anchors like `<a id="sinais"></a>` but links use `#sinais`
- **Fix**: Ensure consistent anchor format, test all TOC links

#### Missing: Cross-notebook References
- **Recommendation**: Add "See Also" boxes:
```markdown
> **🔗 Related**: Lab03 covers Morse decoding in detail. Lab04 explores time signal encoding.
```

### 2. Visualization Quality

#### Issue: Inconsistent Figure Styling
- **Current**: Mix of `setup_graph()`, raw `plt.figure()`, `figsize` variations
- **Recommendation**: 
  - Enforce consistent style via `utils.setup_plot()`
  - Create style guide: fonts, colors, DPI, aspect ratios
  - Add `plt.style.use('seaborn-v0_8-whitegrid')` at notebook start

#### Issue: Low-Resolution Outputs
- **Current**: Default DPI often too low for spectrogram detail
- **Recommendation**: 
  ```python
  # At notebook start
  plt.rcParams["figure.dpi"] = 150
  plt.rcParams["savefig.dpi"] = 300
  ```

### 3. Accessibility

#### Missing: Alt Text for Images
- **Current**: External images (Wikimedia) have no alt text
- **Recommendation**: Add descriptive alt text for all images

#### Missing: Colorblind-safe Colormaps
- **Current**: Custom colormaps may not be colorblind-safe
- **Recommendation**: 
  - Test with `colorcet` or `cmocean` colormaps
  - Provide colorblind-safe option in `utils.py`

---

## Content-Specific Suggestions

### Lab01: Signal Analysis
| Priority | Suggestion |
|----------|------------|
| High | Add audio playback speed control widget |
| High | Include wavelet transform comparison (CWT vs STFT) |
| Medium | Add "Design Your Own Signal" exercise |
| Medium | Explain window functions (Hamming, Hann, Blackman) with visual comparison |
| Low | Add 3D surface plot option for spectrograms |

### Lab02: VLF Introduction
| Priority | Suggestion |
|----------|------------|
| High | Add interactive transmitter database (filter by frequency, country, type) |
| High | Include propagation mode visualization (ground wave vs sky wave) |
| Medium | Add real-time VLF monitoring link (WebSDR integration) |
| Medium | Solar flare / SID detection mini-project |
| Low | Historical transmitter timeline visualization |

### Lab03: Morse & SAQ
| Priority | Suggestion |
|----------|------------|
| High | Build automatic Morse decoder (threshold + timing analysis) |
| High | Add SAQ transmission schedule calendar integration |
| Medium | Include FSK/PSK digital mode examples (RDL modes) |
| Medium | CW practice trainer with Koch method progression |
| Low | Alexanderson alternator physics deep-dive |

### Lab04: Time Stations
| Priority | Suggestion |
|----------|------------|
| **Critical** | Complete the "Under Development" sections |
| High | Implement DCF77/MSF/Beta decoders in Python |
| High | Add NTP/PTP comparison exercise |
| Medium | Leap second handling demonstration |
| Medium | Multi-station time synchronization accuracy analysis |

### Lab05: Alpha Navigation
| Priority | Suggestion |
|----------|------------|
| **Critical** | Complete the "Under Development" sections |
| High | Implement hyperbolic position fixing algorithm |
| High | Add Omega/LORAN-C comparison |
| Medium | TDOA (Time Difference of Arrival) visualization |
| Medium | Error ellipse computation for position uncertainty |

---

## Infrastructure & Workflow

### 1. Testing & CI/CD
| Item | Status | Recommendation |
|------|--------|----------------|
| Notebook execution tests | ❌ Missing | Add GitHub Action: `nbconvert --execute` on PR |
| Unit tests for utils.py | ❌ Missing | Add `pytest` tests in `tests/` directory |
| Media file integrity | ❌ Missing | Add SHA256 checksums, verify on CI |
| Link checking | ❌ Missing | Add `lychee` or `markdown-link-check` to CI |

### 2. Documentation
| Item | Status | Recommendation |
|------|--------|----------------|
| API docs for utils.py | ⚠️ Docstrings only | Generate with Sphinx/pdoc |
| User guide / tutorial | ❌ Missing | Create JupyterBook site |
| Teacher/instructor guide | ❌ Missing | Pedagogical notes per lab |
| Installation guide | ⚠️ Partial | Expand with conda/pip/venv options |

### 3. Distribution
| Channel | Status | Recommendation |
|---------|--------|----------------|
| Binder | ❌ Not configured | Add `requirements.txt` + `postBuild`, enable |
| Google Colab | ❌ Not tested | Add Colab badges, test GPU runtime |
| Static HTML export | ❌ Missing | Add `jupyter-book build` or `nbconvert` to HTML |
| Docker | ❌ Missing | Provide `Dockerfile` for reproducible env |

---

## Quick Wins (Can Implement Today)

1. **Add `requirements.txt`** with pinned versions
2. **Create `scripts/download_media.py`** with checksums
3. **Add learning objectives** to each notebook
4. **Fix all anchor links** in TOC
5. **Standardize figure DPI** at notebook start
6. **Remove duplicate functions** in Lab02
7. **Add difficulty/time metadata** to each lab
8. **Create `config.py`** for shared constants

---

## Medium-term Projects (1-2 weeks)

1. **Complete Lab04 & Lab05** content
2. **Build automatic Morse decoder** in utils.py
3. **Implement DCF77/MSF/Beta decoders**
4. **Add hyperbolic navigation solver**
5. **Set up GitHub Actions CI** for notebook execution
6. **Generate Sphinx API docs** for utils.py
7. **Create JupyterBook** documentation site

---

## Long-term Vision (1+ months)

1. **Interactive web app** (Streamlit/Plotly Dash) for live VLF analysis
2. **Mobile-friendly** responsive notebook views
3. **Multi-language support** (ES, FR, DE) via gettext
4. **Citizen science integration** (auto-submit SID reports)
5. **ML-enhanced** signal classification notebook
6. **Hardware companion** guide (RTL-SDR, loop antenna builds)
7. **Academic partnerships** for curriculum integration

---

## Appendix: Notebook Quality Checklist

Use this for each notebook review:

- [ ] Valid JSON, executes without errors (first 5 cells)
- [ ] Learning objectives stated
- [ ] Prerequisites listed
- [ ] Estimated time indicated
- [ ] All media files exist and load
- [ ] TOC anchors work
- [ ] Consistent function imports from utils
- [ ] No duplicate code definitions
- [ ] Figures have labels, titles, units
- [ ] Colorblind-safe colormaps
- [ ] Exercises have worked examples
- [ ] "Check Understanding" questions included
- [ ] Cross-references to other labs
- [ ] License/attribution for external content

---

*Document Version: 1.0*  
*Last Updated: 2026-12-11*  
*License: CC-BY-SA 4.0*