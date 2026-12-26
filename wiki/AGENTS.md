# Rules for agents working on the wiki

These rules apply to any AI agent that writes or edits files in `wiki/`. They add to the
project rules in the root `AGENTS.md`. They replace the earlier rules in `.kilo/agent/`.

## Purpose

The wiki is a visual, didactic guide to VLF observation for pre-university teachers and
students. It converges to a PDF book and stays an Open Knowledge Format (OKF) v0.3 bundle.
Explain with observations, figures and pre-calculus whenever possible.

## Files

- One concept per file, named `{nn}-{slug}.md`, where `nn` is the section number (01–06),
  for example `03-rdl-fsk.md`.
- The Portuguese version sits next to it as `{nn}-{slug}-pt.md`, with
  `x-translation-of: {nn}-{slug}` in its frontmatter.
- Every concept is listed in its section's `index.md`, or it will be missing from the book.
- Figures go in `assets/<topic>/`, built by a script in `figures/`, one file per language
  (`_en`, `_pt`). Use the colours in "Colour palette" of
  the root `AGENTS.md`.
- Every concept or method has a figure next to the text that explains it, and every
  transmitter or receiving station has a map the first time it appears (root `AGENTS.md`).
- Subdirectory `index.md` files and `log.md` have no frontmatter (OKF rule).

## Frontmatter of a concept

```yaml
---
type: Reference            # Reference, Tutorial, Standard, Playbook or AttestedComputation
title: ...
description: ...
okf_version: "0.3"
generated:
  by: agent:<model-id>     # the agent that wrote the page, never human:
  at: "<ISO 8601 time>"
status: draft
tags: [...]
sources:
  - id: short-id
    resource: <URL or DOI link>
    title: ...
    author: ...
    last_modified: "<date>"
    classification: source:official | source:official-publication | source:community | source:commercial
---
```

## Writing

Follow "Writing rules" in the root `AGENTS.md`: one central idea per page, context-content-
conclusion at every scale, a straight logical order, and an ending that answers the opening
question and states the limits. Write the outline before the text.

## Sources

- Never cite a source you have not opened. Never invent a DOI, URL, author or title.
- Prefer academic publications and national institutions (for example BIPM, PTB, NPL).
  Community sources (vlf.it, UDXF, blogs, wikis) are tagged `source:community`, never
  `source:official`, and are named as such in the text.
- Every factual claim cites a source with a footnote `[^id]` whose `id` is in `sources`, and
  every footnote has a definition `[^id]: ...` in the page, so it survives in the PDF.
- If a number cannot be found in an opened source, remove it rather than keep it unsourced.
- Do not list files, functions or pages that do not exist. Planned pages are written as
  plain text, without a file name or link.

## Review

- Only a person adds `human:` entries to `verified` or sets `status: stable`.
- An agent never writes a `verified` entry with a `human:` actor.

## Language and format

- English is primary, Portuguese secondary. Write both in the same task, with the same
  sections, tables, figures and footnotes. After updating a Portuguese page run
  `uv run python scripts/check.py --stamp <page-pt.md>`.
- Plain Markdown, GFM tables, relative links, no raw HTML.

## Log and checks

- Add an entry to `log.md` for each change: date, pages, what changed and why.
- Before finishing run `uv run python scripts/check.py` (add `--online` when sources or links
  changed) and report no new errors.
