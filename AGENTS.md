# VLF-LAB Agents Configuration

## Project Overview
VLF-LAB is a collection of Jupyter notebooks for Very Low Frequency (VLF) signal analysis and research.

## Structure
```
VLF-LAB/
├── AGENTS.md           # This file
├── README.md           # Project documentation
├── pyproject.toml      # uv/pip project configuration
├── scripts/check.py    # Repository consistency checks
├── tests/              # pytest tests
├── wiki/               # OKF knowledge bundle, future PDF book
├── .gitignore
├── docs/
│   ├── vlf-lab-vision.md     # STEAM educational potential
│   ├── vlf-resources.md      # Curated VLF references & links
│   ├── roadmap.md            # Improvement checklist (EN)
│   └── roadmap-pt.md         # Improvement checklist (PT)
├── labs/
│   ├── utils.py        # Utility functions for notebooks
│   ├── media/          # Media assets (images, audio, etc.)
│   └── notebooks/      # Jupyter notebooks
│       ├── en/         # English notebooks (5 labs)
│       └── pt/         # Portuguese notebooks (5 labs)
```

## Purpose and audience
A visual, didactic guide to VLF observation for pre-university teachers and students.
Focus on observations and signal analysis, with pre-calculus explanations whenever possible;
receiver and amplifier electronics come second. The work to do is in `docs/roadmap.md`.

## Non-negotiable rules
- **Bilingual**: English is primary, Portuguese secondary. Everything written in one is written
  in the other in the same task (`page.md` + `page-pt.md`, `notebooks/en` + `notebooks/pt`,
  `roadmap.md` + `roadmap-pt.md`). After updating a translation run
  `uv run python scripts/check.py --stamp <page-pt.md>`.
- **Figure palettes are kept**: use `colormap_vlf_standard()`, `colormap_vlf_high_res()` and
  the colormaps already in the notebooks. Do not restyle existing figures.
- **PDF book**: the wiki converges to a PDF book and stays an OKF v0.3 bundle. Plain Markdown,
  GFM tables, `[^id]` footnotes with definitions, relative links, no raw HTML. Subdirectory
  `index.md` and `log.md` files have no frontmatter.
- **Sources**: never cite a source you have not opened. Never invent a DOI, URL or author.
- **Human review**: only a person adds `human:` entries to `verified` or sets `status: stable`.
- **Every concept or method comes with an illustration**: a diagram, plot or figure next to
  the text that introduces it (in notebooks and wiki pages), in both languages. Diagram
  scripts live in `figures/` and are listed in `figures/make_all.py`.
- **Every new transmitter or receiving station comes with a map**: the first time a station
  appears in a lab or wiki page, show a map with its location (and the stations it is used
  with). Coordinates go in `TRANSMITTERS` / `RECEIVING_SITES` in `labs/utils.py`, with a
  comment naming the opened source.
- **Notebooks** are valid `.ipynb` JSON. Edit them with `nbformat`, never as free text.
- **One agent at a time** on a working copy.

## Definition of done
`uv run pytest` passes, and `uv run python scripts/check.py --execute` reports no new error
compared with before the task (add `--online` when sources or links changed).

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