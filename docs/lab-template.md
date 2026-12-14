# Lab template

Every lab follows the same order, so that teachers and students always know where they are.
The notebooks in `labs/notebooks/en` and `labs/notebooks/pt` have the same cells in the same
order.

1. **Title and header.** One markdown cell with:
   - **Question:** the question the lab answers, in everyday words;
   - **In this lab you will:** three or four goals, each starting with a verb;
   - **You need:** the earlier labs and the school maths used;
   - **Time:** an estimate in minutes.
2. **Setup.** One code cell with the imports and `from utils import *`. Coordinates come from
   `RECEIVING_SITES`, `TRANSMITTERS` and `ALPHA_STATIONS` in `labs/utils.py`.
3. **Sections**, each built as:
   - a short text that asks something;
   - a figure or a sound from a real recording in `labs/media/`;
   - the maths, with pre-calculus where possible, worked once with numbers;
   - **Try it:** a slider or a small change to the code;
   - one idea per code cell.
4. **Explorations.** Exercises with real recordings, after a worked example of the same kind.
5. **Check your understanding.** Four or five short questions; each answer is hidden in a
   `<details>` block.
6. **Links and references.** Sources that were opened, preferably academic or from national
   institutions.

Rules that apply everywhere:

- Figures keep the palettes of `colormap_vlf_standard()` and `colormap_vlf_high_res()`.
- Images have an alternative text that describes them.
- Figures shared with the wiki are built by the scripts in `figures/` and linked from
  `wiki/assets/`.
- The Portuguese notebook prints and draws its labels in Portuguese.
