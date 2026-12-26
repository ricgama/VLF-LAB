<picture>
  <source media="(prefers-color-scheme: dark)" srcset="labs/media/shared/banner_dark.svg">
  <img alt="VLF-LAB" src="labs/media/shared/banner_light.svg">
</picture>

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ricgama/VLF-LAB/master)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11.5+](https://img.shields.io/badge/python-3.11.5+-blue.svg)](https://www.python.org/downloads/)

Versão portuguesa: [README-pt.md](README-pt.md).

**VLF-LAB** is a collection of Jupyter notebooks for **Very Low Frequency (VLF)** signal analysis and research, designed as an open educational resource introducing **mathematics, physics, and telecommunications** through hands-on radio signal analysis.

---

## Educational Vision

VLF-LAB transforms the invisible world of low-frequency radio into a tangible, audible, and visualizable playground for **STEAM education** (Science, Technology, Engineering, Arts, Mathematics). Students work with real VLF recordings to explore:

- **Mathematics**: Fourier analysis, sampling theory, wave superposition, spherical geometry, angles and bearings
- **Physics**: Electromagnetic propagation, ionospheric physics, waveguide modes, solar-terrestrial interactions
- **Telecommunications**: Morse code (CW), time signals (DCF77, MSF), navigation systems (Alpha, Beta), military VLF, radio direction finding
- **History**: the SAQ Alexanderson alternator, Watson-Watt and the first direction finders, HF/DF in the Second World War
- **Engineering**: Receiver design, antenna theory, signal processing, spectrogram analysis

---

## Labs Overview

| Lab | Title | Focus | Status |
|-----|-------|-------|--------|
| **01** | Signal Analysis | Sampling, FFT, Spectrograms, Resolution trade-offs | Complete |
| **02** | VLF Introduction | VLF band, Transmitters, Mapping, Distance/Azimuth | Complete |
| **03** | Morse & SAQ | CW decoding, Alexanderson alternator, UNESCO heritage | Complete |
| **04** | Time Stations | DCF77, MSF, Beta (Russian), Time encoding | Complete |
| **05** | Alpha Navigation | Hyperbolic navigation, Russian Alpha system | Complete |
| **06** | Radio Direction Finding | Crossed loops, Watson-Watt, spectrogram coloured by direction | Complete |
| **07** | Solar Flares and SIDs | Day and night, sudden ionospheric disturbances, GOES X-rays | Planned |
| **08** | Natural Radio | Sferics, tweeks, whistlers | Planned |

Each lab is available in **English** (`labs/notebooks/en/`) and **Portuguese** (`labs/notebooks/pt/`), cell by cell. Each starts with a question, learning goals, prerequisites and estimated time, gives a worked example before each exploration, and ends with "check your understanding" questions.

The [`wiki/`](wiki/) holds the background pages (fundamentals, VLF physics, telecommunications, signal processing, hardware, education) and is written to become a PDF book.

---

## Quick Start

### Using `uv` (Recommended - Fastest)

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/ricgama/VLF-LAB
cd VLF-LAB

# Create virtual environment and install dependencies
uv sync --all-extras

# Activate environment
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install Jupyter kernel
uv run python -m ipykernel install --name vlf-lab --user

# Launch Jupyter
uv run jupyter lab
```

### Using pip

```bash
git clone https://github.com/ricgama/VLF-LAB
cd VLF-LAB

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -e .[dev]

# Install Jupyter kernel
python -m ipykernel install --name vlf_lab --user

# Launch Jupyter
jupyter lab
```

---

## Repository Structure

```
VLF-LAB/
├── AGENTS.md                 # Agent/project guidelines
├── README.md                 # This file (PT: README-pt.md)
├── LICENSE                   # MIT (code)
├── LICENSE-CONTENT.md        # CC BY-SA 4.0 (educational content)
├── pyproject.toml            # uv/pip project configuration
├── docs/
│   ├── vlf-lab-vision.md     # STEAM educational potential
│   ├── vlf-resources.md      # VLF references, and the sources opened and checked
│   ├── lab-template.md       # How a lab is organised (EN, PT)
│   ├── roadmap.md            # Improvement checklist (EN)
│   └── roadmap-pt.md         # Improvement checklist (PT)
├── figures/                  # Scripts that build the wiki and notebook figures
├── scripts/check.py          # Repository consistency checks
├── tests/                    # pytest tests for utils.py and the checks
├── wiki/                     # Background pages (OKF bundle, future PDF book)
├── labs/
│   ├── utils.py              # Shared utilities (signal processing, mapping, decoding, direction finding)
│   ├── media/                # Audio and images, one folder per lab (see its README)
│   └── notebooks/
│       ├── en/               # English notebooks (6 labs)
│       └── pt/               # Portuguese notebooks (6 labs)
```

---

## Development

### Install Development Dependencies

```bash
# With uv (recommended)
uv sync --all-extras

# With pip
pip install -e .[dev]
```

### Code Quality

```bash
# Format code
uv run ruff format .
uv run black .

# Lint
uv run ruff check .

# Type check
uv run mypy labs/utils.py

# Run tests
uv run pytest

# Repository consistency (notebooks, media, wiki, translations, palettes)
uv run python scripts/check.py --execute --online
```

### Notebook Quality

```bash
# Validate notebooks execute (requires media files)
uv run nbqa ruff check labs/notebooks/

# Check links in markdown
uv run lychee docs/*.md README.md
```

---

## Documentation

- **[STEAM Vision](docs/vlf-lab-vision.md)** - Educational philosophy & activity ideas
- **[VLF Resources](docs/vlf-resources.md)** - Comprehensive reference links
- **[Roadmap](docs/roadmap.md)** ([PT](docs/roadmap-pt.md)) - Improvement checklist

---

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `numpy`, `scipy` | Numerical computing, FFT, signal processing |
| `matplotlib` | Plotting, spectrograms, waterfall displays |
| `cartopy` | Geographic projections, transmitter mapping |
| `soundfile` | Audio I/O (WAV/FLAC) |
| `ipywidgets` | Interactive widgets in notebooks |
| `tqdm` | Progress bars for long computations |

---

## Media Files

The `labs/media/` directory contains real VLF recordings:

- **Transmitter recordings**: SAQ (17.2 kHz), DCF77 (77.5 kHz), MSF (60 kHz), Alpha, Beta, RDL, military VLF
- **One loop in four positions** (Avelinha, Portugal, 2011), for direction finding with a single antenna
- **Three-channel recording** (two crossed loops and a vertical antenna) from Todmorden, England, for direction finding
- **Natural radio**: Sferics, whistlers (when available)
- **Audio examples**: Morse code, DTMF, hidden spectrogram images
- **Test signals**: Cow, crickets, housefly for spectral analysis practice

Origin, place, receiver and licence of every file are listed in [`labs/media/README.md`](labs/media/README.md).

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run quality checks (`uv run ruff check . && uv run black --check .`)
5. Commit (`git commit -m 'Add amazing feature'`)
6. Push (`git push origin feature/amazing-feature`)
7. Open a Pull Request

See the [Roadmap](docs/roadmap.md) for what to do next.

---

## License

This project is licensed under the **MIT License** for code ([LICENSE](LICENSE)) and **CC BY-SA 4.0** for educational content: notebooks, wiki, documentation and the figures made by `figures/` ([LICENSE-CONTENT.md](LICENSE-CONTENT.md)).

The recordings and images in `labs/media/` are not all covered by it: material from other authors keeps its own terms, listed in [`labs/media/README.md`](labs/media/README.md).

## Acknowledgements

- The late **Paul Nicholson, G8LMD**, whose three-channel Todmorden recording of 20 February 2012 and explanations of direction finding are the basis of Lab06. He gave them to this project in 2012.
- **Poul-Henning Kamp**, whose recordings of the VLF and LF band in Slagelse, Denmark, during the leap seconds of 31 December 2005 and 31 December 2008 are used in Lab04 and, for Loran-C, in Lab05. He gave them to this project in 2026.
- **Lionel Loudet**, whose SID monitoring station A118 publishes its data under CC BY-NC-SA 3.0.
- The authors of the historical images in Lab06, from Wikimedia Commons (credited in each caption).
- The VLF community at [vlf.it](http://www.vlf.it/), whose pages are cited throughout the labs.

---

## Contact

- **Issues**: [GitHub Issues](https://github.com/ricgama/VLF-LAB/issues)

---

*VLF-LAB - Making the invisible radio spectrum visible, audible, and explorable.*