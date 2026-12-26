"""README banner: a spectrum above a waterfall as an icon, and the project name.

The waterfall is "VLF" in Morse code: V (...-), L (.-..) and F (..-.) all last
nine Morse units, so the three rows have the same width.
"""

import math

from matplotlib.colors import to_hex
from style import NAVY as NAVY_RGB
from style import ROOT, TIME_SIGNAL_CMAP

OUTPUT = ROOT / "labs" / "media" / "shared"
MORSE_ROWS = ("...-", ".-..", "..-.")
WIDTH, HEIGHT = 1300, 233
TILE_X, TILE_Y, TILE_SIZE = 59, 20, 193
# Drawn spectrum: (position across the tile from 0 to 1, height, width) of each peak
PEAKS = ((0.17, 0.62, 0.035), (0.46, 1.0, 0.035), (0.80, 0.45, 0.035))
TOP = 67  # centre line of the top strokes; letters are 100 high

# Colours of the project spectrograms, from the noise floor to the strongest signal
WHITE = "#ffffff"
PALE = to_hex(TIME_SIGNAL_CMAP(0.7))
LILAC = to_hex(TIME_SIGNAL_CMAP(0.78))
NAVY = to_hex(NAVY_RGB)
WINE = to_hex(TIME_SIGNAL_CMAP(0.95))

# The icon has the white background of a spectrogram in both themes
TILE = {"fill": WHITE, "edge": NAVY, "line": NAVY, "dot": NAVY, "dash": WINE}
THEMES = {
    "light": {"text": NAVY, "dash": WINE},
    "dark": {"text": PALE, "dash": LILAC},  # WINE is too dark on black
}

# Letters as strokes: (path relative to the left edge and top line, width)
GLYPHS = {
    "V": ("M0 0 L36 100 L72 0", 72),
    "L": ("M0 0 V100 H60", 60),
    "F": ("M64 0 H0 V100 M0 50 H50", 64),
    "-": ("M0 50 H54", 54),
    "A": ("M0 100 L36 0 L72 100 M13 64 H59", 72),
    "B": ("M0 0 V100 H46 L64 84 V66 L46 50 L60 36 V16 L44 0 H0 M0 50 H46", 64),
}


def spectrum(left, width, baseline, height):
    """Return the SVG line of a spectrum with the peaks of ``PEAKS``.

    Args:
        left: Left end of the line.
        width: Length of the line.
        baseline: Vertical position of the noise floor.
        height: Height of a peak of 1.
    """
    points = []
    for step in range(101):
        x = step / 100
        level = sum(h * math.exp(-(((x - x0) / w) ** 2) / 2) for x0, h, w in PEAKS)
        points.append(f"{left + x * width:.1f},{baseline - level * height:.1f}")
    return (
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{TILE["line"]}" '
        'stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def icon():
    """Return the SVG elements of the rounded tile: spectrum and Morse rows."""
    unit = 15
    left = TILE_X + (TILE_SIZE - 9 * unit) / 2
    parts = [
        f'<rect x="{TILE_X + 4}" y="{TILE_Y + 4}" width="{TILE_SIZE - 8}" '
        f'height="{TILE_SIZE - 8}" rx="38" fill="{TILE["fill"]}" stroke="{TILE["edge"]}" '
        'stroke-width="8"/>',
        spectrum(left + 3, 9 * unit - 6, baseline=TILE_Y + 88, height=60),
    ]
    for row, code in enumerate(MORSE_ROWS):
        y = TILE_Y + 113 + row * 26
        x = left
        for symbol in code:
            length = 3 * unit if symbol == "-" else unit
            colour = TILE["dash"] if symbol == "-" else TILE["dot"]
            parts.append(
                f'<rect x="{x:g}" y="{y - unit / 2:g}" width="{length}" '
                f'height="{unit}" rx="{unit / 2:g}" fill="{colour}"/>'
            )
            x += length + unit
    return parts


def wordmark(theme):
    """Return the SVG elements of the name VLF-LAB.

    Args:
        theme: Entry of ``THEMES`` with the colours of the text and the dash.
    """
    spacing = 60
    parts = []
    x = 381
    for letter in "VLF-LAB":
        path, width = GLYPHS[letter]
        colour = theme["dash"] if letter == "-" else theme["text"]
        parts.append(
            f'<path d="{path}" transform="translate({x} {TOP})" fill="none" stroke="{colour}" '
            'stroke-width="17" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        x += width + spacing
    return parts


def main():
    """Write the banner for light and dark backgrounds."""
    for name, theme in THEMES.items():
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
            f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="VLF-LAB">',
            *icon(),
            *wordmark(theme),
            "</svg>",
        ]
        path = OUTPUT / f"banner_{name}.svg"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
