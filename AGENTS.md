# VLF-LAB Agents Configuration

## Project Overview
VLF-LAB is a collection of Jupyter notebooks for Very Low Frequency (VLF) signal analysis and research.

## Structure
```
VLF-LAB/
├── AGENTS.md           # This file
├── README.md           # Project documentation
├── pyproject.toml      # uv/pip project configuration
├── .gitignore
├── docs/
│   ├── vlf-lab-vision.md     # STEAM educational potential
│   ├── vlf-resources.md      # Curated VLF references & links
│   ├── notebook-improvements.md  # Technical/pedagogical analysis
│   └── future-development.md # Roadmap & equivalent projects
├── labs/
│   ├── utils.py        # Utility functions for notebooks
│   ├── media/          # Media assets (images, audio, etc.)
│   └── notebooks/      # Jupyter notebooks
│       ├── en/         # English notebooks (5 labs)
│       └── pt/         # Portuguese notebooks (5 labs)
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
1. Install dependencies: `uv sync --all-extras`
2. Activate environment: `source .venv/bin/activate`
3. Run notebooks in `labs/notebooks/`
4. Shared utilities go in `labs/utils.py`
5. Media assets go in `labs/media/`

## Key Files
- `labs/utils.py` - Common utility functions for signal processing, plotting, etc.
- `pyproject.toml` - Project configuration and dependencies