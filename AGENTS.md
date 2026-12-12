# VLF-LAB Agents Configuration

## Project Overview
VLF-LAB is a collection of Jupyter notebooks for Very Low Frequency (VLF) signal analysis and research.

## Structure
```
VLF-LAB/
├── AGENTS.md           # This file
├── README.md           # Project documentation
├── environment.yml     # Conda environment configuration
├── postBuild           # Post-build script
├── labs/
│   ├── utils.py        # Utility functions for notebooks
│   ├── media/          # Media assets (images, audio, etc.)
│   └── notebooks/      # Jupyter notebooks
│       ├── Lab01 - Análise de Sinal.ipynb
│       ├── Lab02 - Intro. VLF.ipynb
│       ├── Lab03 - Morse & SAQ.ipynb
│       ├── Lab04 - Time Stations.ipynb
│       └── Lab05 - ALPHA.ipynb
```

## Agent Guidelines

### Code Style
- Python code follows PEP 8 and **Ruff** linting rules (see `pyproject.toml` for configuration)
- Run `uv run ruff check .` and `uv run ruff format .` before committing
- Notebooks should be executable top-to-bottom
- Utility functions in `labs/utils.py` should be well-documented with docstrings

### Code Quality Verification
- All Python code must pass `ruff check` with zero errors
- All Python code must be formatted with `ruff format`
- Type hints encouraged for new functions
- Run `uv run pytest` for unit tests (when available)

### Notebook Conventions
- Each notebook is a self-contained lab exercise
- Import utils from `labs.utils` using relative imports
- Media assets referenced from `labs/media/`

### Development Workflow
1. Activate conda environment: `conda env create -f environment.yml`
2. Run notebooks in `labs/notebooks/`
3. Shared utilities go in `labs/utils.py`
4. Media assets go in `labs/media/`

## Key Files
- `labs/utils.py` - Common utility functions for signal processing, plotting, etc.
- `environment.yml` - Python dependencies (numpy, scipy, matplotlib, jupyter, etc.)
- `postBuild` - Runs after environment creation (installs additional packages)