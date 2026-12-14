# Figures

Code that builds the figures in [`wiki/assets/time-signals/`](../wiki/assets/time-signals/) and
[`wiki/assets/alpha/`](../wiki/assets/alpha/), used by the Lab 4 and Lab 5 notebooks, the wiki and the future PDF book.

```bash
uv run python figures/make_all.py
```

| Script | Figures | Data |
|--------|---------|------|
| `diagrams.py` | MSF and DCF77 code and signal diagrams (SVG) | none |
| `recordings.py` | one-minute exercises and solutions, band overview, Beta figures | `labs/media/lab04/` |
| `station_map.py` | map of the receiving site and transmitters | Natural Earth (downloaded by cartopy) |
| `alpha.py` | Alpha band spectrum, two cycles of pulses, average 3.6 s cycle, lines of position | `labs/media/lab05/` |
| `rdl.py` | Morse key and FSK diagram (SVG), the two RDL tones, the message in rows, decoding | `labs/media/lab03/` |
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
