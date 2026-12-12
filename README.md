# VLF-LAB

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ricgama/VLF-LAB/master)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

![VLF-LAB](labs/media/saq.png)

**VLF-LAB** is a collection of Jupyter notebooks for **Very Low Frequency (VLF)** signal analysis and research, designed as an open educational resource introducing **mathematics, physics, and telecommunications** through hands-on radio signal analysis.

---

## Educational Vision

VLF-LAB transforms the invisible world of low-frequency radio into a tangible, audible, and visualizable playground for **STEAM education** (Science, Technology, Engineering, Arts, Mathematics). Students work with real VLF recordings to explore:

- **Mathematics**: Fourier analysis, sampling theory, wave superposition, spherical geometry
- **Physics**: Electromagnetic propagation, ionospheric physics, waveguide modes, solar-terrestrial interactions
- **Telecommunications**: Morse code (CW), time signals (DCF77, MSF), navigation systems (Alpha, Beta), military VLF
- **Engineering**: Receiver design, antenna theory, signal processing, spectrogram analysis
- **Arts**: Spectrogram art (Aphex Twin style), audio visualization, Morse as rhythm

---

## Labs Overview

| Lab | Title | Focus | Status |
|-----|-------|-------|--------|
| **01** | Signal Analysis | Sampling, FFT, Spectrograms, Resolution trade-offs | Complete |
| **02** | VLF Introduction | VLF band, Transmitters, Mapping, Distance/Azimuth | Complete |
| **03** | Morse & SAQ | CW decoding, Alexanderson alternator, UNESCO heritage | Complete |
| **04** | Time Stations | DCF77, MSF, Beta (Russian), Time encoding | In Development |
| **05** | Alpha Navigation | Hyperbolic navigation, Russian Alpha system | In Development |

Each lab is available in **Portuguese** (`labs/notebooks/pt/`) and **English** (`labs/notebooks/en/`).

---

## Quick Start

### Option 1: Using `uv` (Recommended - Fastest)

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

### Option 2: Using Conda (Traditional)

```bash
git clone https://github.com/ricgama/VLF-LAB
cd VLF-LAB

# Create environment from environment.yml
conda env create -f environment.yml
conda activate vlf_lab

# Install Jupyter kernel
python -m ipykernel install --name vlf_lab --user

# Launch Jupyter
jupyter lab
```

### Option 3: Using pip

```bash
git clone https://github.com/ricgama/VLF-LAB
cd VLF-LAB

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -e .[dev,docs]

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
├── README.md                 # This file
├── pyproject.toml            # uv/pip project configuration
├── environment.yml           # Conda environment
├── postBuild                 # Binder post-build script
├── .gitignore
├── docs/
│   ├── vlf-lab-vision.md     # STEAM educational potential
│   ├── vlf-resources.md      # Curated VLF references & links
│   ├── notebook-improvements.md  # Technical/pedagogical analysis
│   └── future-development.md # Roadmap & equivalent projects
├── labs/
│   ├── utils.py              # Shared utilities (signal processing, mapping, viz)
│   ├── media/                # Audio recordings & images
│   └── notebooks/
│       ├── en/               # English notebooks (5 labs)
│       └── pt/               # Portuguese notebooks (5 labs)
```

---

## Development

### Install Development Dependencies

```bash
# With uv (recommended)
uv sync --all-extras

# With pip
pip install -e .[dev,docs]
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

# Run tests (when available)
uv run pytest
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
- **[Notebook Improvements](docs/notebook-improvements.md)** - Analysis & suggestions
- **[Future Development](docs/future-development.md)** - Roadmap & project survey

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

- **Transmitter recordings**: SAQ (17.2 kHz), DCF77 (77.5 kHz), MSF (60 kHz), Alpha, Beta, military VLF
- **Natural radio**: Sferics, whistlers (when available)
- **Audio examples**: Morse code, DTMF, hidden spectrogram images
- **Test signals**: Cow, crickets, housefly for spectral analysis practice

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run quality checks (`uv run ruff check . && uv run black --check .`)
5. Commit (`git commit -m 'Add amazing feature'`)
6. Push (`git push origin feature/amazing-feature`)
7. Open a Pull Request

See [Notebook Improvements](docs/notebook-improvements.md) for prioritized enhancement ideas.

---

## License

This project is licensed under the **MIT License** for code and **CC-BY-SA 4.0** for educational content (notebooks, documentation).

---

## Contact

- **Issues**: [GitHub Issues](https://github.com/ricgama/VLF-LAB/issues)
- **Discussions**: [GitHub Discussions](https://github.com/ricgama/VLF-LAB/discussions)

---

*VLF-LAB - Making the invisible radio spectrum visible, audible, and explorable.*