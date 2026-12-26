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
  the colormaps already in the notebooks. Do not restyle existing figures. New diagrams use
  the colours in "Colour palette" below.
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
- **Writing** in the wiki and the notebooks follows the section "Writing rules" below.
- **Notebooks** are valid `.ipynb` JSON. Edit them with `nbformat`, never as free text.
- **One agent at a time** on a working copy.

## Colour palette
The colours come from the project spectrograms, from no signal to the strongest signal.

| Colour | Value | Use |
|--------|-------|-----|
| White | `#ffffff` | background, no signal |
| Light grey | `#f0f0f1` | text on a dark background |
| Lilac | `#9b9bbe` | weak signal, accent on a dark background |
| Navy | `#191970` | main colour: signal, lines and text |
| Wine | `#5d0c35` | accent on a light background |
| Dark red | `#990000` | strongest signal |

- New diagrams use only these colours. Geographic maps may also colour land and sea.
- `colormap_direction()` (a colour wheel) is only for directions, as in Lab06.
- In code, take `NAVY`, `RED` and `TIME_SIGNAL_CMAP` from `figures/style.py`.

## Writing rules (wiki and notebooks)
Adapted from Kording and Mensh, "Ten simple rules for structuring papers"
(<https://doi.org/10.1101/088278>), for lessons instead of research papers.

**Principles**
1. **One central idea per page or lab.** The title states it. A reader should be able to say
   it in one sentence afterwards; if not, split or refocus the text.
2. **Write for someone who does not know the subject**: a student or teacher meeting VLF for
   the first time. Define each term and symbol when it first appears, avoid jargon, and keep
   lists short, because working memory is limited.
3. **Context, content, conclusion**, at every scale. The opening says why the question
   matters, the body answers it, the end says what to remember. In a paragraph, the first
   sentence gives the topic and the last one the point.
4. **Straight logical order.** Treat each subject in one place, keep related ideas together
   and do not jump back and forth (A-B-A). Only the central idea is repeated. Order by the
   logic of the explanation, not by the order in which the work was done.
5. **Parallel form for parallel ideas**, and one word per concept: do not alternate synonyms.

**Parts of a page or lab**
- **Opening**: go from the broad subject to the precise question, then say how the page or lab
  answers it. In the wiki, `description` in the frontmatter is the abstract: question, approach
  and answer in one or two sentences.
- **Body**: a sequence of steps, each relying on the ones before. Each step asks a question,
  shows the observation, figure or calculation, and ends with the answer. In a notebook, the
  Markdown before a code cell asks the question and the Markdown after it reads the result.
- **Headings and figures** tell the story on their own to a reader who skips the text. A
  caption says what to see, not only what is plotted.
- **Ending**: answer the opening question, state the limits (what the recording or method
  cannot show, what we do not know) and say where the idea leads next.

**Process**
- Outline first: one plain sentence per paragraph or cell, each with a role in the story.
- Spend most effort on what is read most: title, opening, figures and headings.
- Reread as a newcomer and rewrite a weak paragraph instead of patching it.

| Sign | Rule to check |
|------|---------------|
| The reader cannot summarise the page in one sentence | One central idea |
| "Why am I being told this?" or "So what?" | Context, content, conclusion |
| The reader stumbles on a passage | Logical order, parallel form, undefined terms |
| The reader does not believe the result | A step or a figure is missing in the body |
| The reader is left with doubts | Limits are missing in the ending |

## Definition of done
`uv run pytest` passes, and `uv run python scripts/check.py --execute` reports no new error
compared with before the task (add `--online` when sources or links changed).

## Agent Guidelines

### Code Style
- Python code follows PEP 8 and **Ruff** linting rules (see `pyproject.toml` for configuration)
- Run `uv run ruff check .` and `uv run ruff format .` before committing
- Notebooks should be executable top-to-bottom
- Utility functions in `labs/utils.py` should be well-documented with Google-style docstrings

### Code Quality Verification
- All Python code must pass `ruff check` with zero errors
- All Python code must be formatted with `ruff format`
- Docstrings follow the [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
  (`Args:`, `Returns:`, `Raises:`, `Examples:`). Older docstrings in NumPy style are converted
  when their function is edited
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