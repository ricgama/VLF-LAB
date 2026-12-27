# Figures

Code that builds the figures in [`wiki/assets/time-signals/`](../wiki/assets/time-signals/),
[`wiki/assets/vlf/`](../wiki/assets/vlf/), [`wiki/assets/alpha/`](../wiki/assets/alpha/), [`wiki/assets/rdl/`](../wiki/assets/rdl/),
[`wiki/assets/rdf/`](../wiki/assets/rdf/) and [`wiki/assets/loran/`](../wiki/assets/loran/), used by the Lab 2 to Lab 6 notebooks, the wiki and the future PDF book.

```bash
uv run python figures/make_all.py
```

| Script | Figures | Data |
|--------|---------|------|
| `banner.py` | README banner, for light and dark backgrounds (SVG, in `labs/media/shared/`) | none |
| `diagrams.py` | MSF and DCF77 code and signal diagrams (SVG) | none |
| `recordings.py` | one-minute exercises and solutions, band overview, Beta figures | `labs/media/lab04/` |
| `station_map.py` | map of the receiving site and transmitters | Natural Earth (downloaded by cartopy) |
| `vlf_intro.py` | a wave between the ground and the ionosphere, by day and by night; distance and azimuth of DHO38 on a map centred on Viseu | Natural Earth, `labs/utils.py` |
| `alpha.py` | Alpha band spectrum, two cycles of pulses, average 3.6 s cycle, lines of position | `labs/media/lab05/` |
| `station_maps.py` | location maps of new receivers and transmitters: Slagelse with DCF77, MSF and HBG; the Alpha receivers; the Loran-C chains | Natural Earth, `labs/utils.py` |
| `hyperbolic.py` | hyperbolic navigation: difference of distance, fix, lanes; Alpha lanes over Europe | `labs/utils.py` |
| `loran.py` | Loran-C transmission sequence: one group of pulses, one cycle of the Lessay chain | `labs/utils.py` |
| `rdl.py` | Morse key and FSK diagram (SVG), the two RDL tones, the message in rows, decoding | `labs/media/lab03/` |
| `rdf.py` | direction finding: a loop and its figure eight, crossed loops, front or back, Watson-Watt display, the Todmorden loops | none |
| `four_positions.py` | one loop turned to four positions in Avelinha: the loop, map of the six transmitters, signal in each position, the two steps to a direction | `labs/media/lab06/`, Natural Earth |
| `style.py` | colour palette of the original figures, spectrogram, saving | |

Figures with text exist in two files, `_en` and `_pt`. Edit the `TEXT` dictionaries and
rebuild; never edit the output files.

A solution figure is only built if the decoded bits pass the parity checks.

`beta_20170828_schedule.npz` is a reduced version (2 s averages, 16–28 kHz) of a
53-minute recording of 1.8 GB that is not in the repository. To rebuild it:

```bash
uv run python figures/recordings.py --schedule-data <path to 28_08_2017_Avelinha.WAV>
```

The scripts replace the Python 2 originals (`Timestations_overlap_*.py`,
`*plot_overlap*.py`, `mapa3.py`).
